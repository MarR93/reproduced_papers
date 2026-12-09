"""Variational compiling of the quantum Fourier transform from state pairs.

Paper Sec. II.C.2 and Methods. The paper grows the circuit with VAns and
optimizes continuous parameters with a modified qFactor that "works with a set
of pairs of states". Neither modification is released, so this module uses a
**fixed** circuit layout of general two-qubit unitaries (substitute for VAns,
documented in LOG.md) and two optimizers:

- ``qfactor``: qFactor-style sweeps. Each gate in turn is replaced by the
  unitary maximizing ``Re sum_i <phi_i| V |psi_i>`` with all other gates fixed
  (SVD of the gate's environment);
- ``adam``: gradient descent with each gate written as ``G = G_0 exp(i H)``,
  ``H`` Hermitian (control optimizer).

Two optimizer objectives (``training.objective``; Phase 3 ambiguity A1 in
LOG.md):

- ``phase_blind``: the paper's stated empirical risk (Eq. 14, up to the
  constant factor 4 of the squared trace distance between pure states),
  ``1 - (1/N) sum_i |<phi_i| V |psi_i>|^2``. The qFactor sweep rephases every
  target before each sweep, ``phi_i <- exp(i chi_i) phi_i`` with
  ``chi_i = arg <phi_i|V|psi_i>``, so it never uses the phase of an
  individual output state. This risk cannot distinguish ``U`` from ``U D``
  for a diagonal unitary ``D`` when all inputs are computational-basis
  states.
- ``phase_sensitive``: ``1 - |(1/N) sum_i <phi_i| V |psi_i>|^2``, the
  natural "pairs of states" form of qFactor's ``|Tr(U^dag V)|`` objective
  (paper ref. [qfactornote]); it uses the relative phases of the classically
  simulated output vectors and leaves only a global phase free.

The reported training and testing losses are always the paper's phase-blind
risk; the objective only drives the optimizer, its stopping rule and restart
selection.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .data import expected_qft_matrix
from .statevector import (
    apply_two_qubit_gate,
    to_flat_state,
    to_tensor_state,
    two_qubit_environment,
    unitary_channel_diamond_distance,
)

Layout = list[tuple[int, int]]


def qft_layout(n_qubits: int) -> Layout:
    """Gate slots of the textbook QFT rewritten in two-qubit gates.

    One slot per controlled phase ``(i, j)``, ``i < j`` (Hadamards are merged
    into neighbouring slots), followed by the bit-reversal swaps
    ``(i, n - 1 - i)``. ``T = n (n - 1) / 2 + floor(n / 2)``.
    """
    if n_qubits < 2:
        raise ValueError("Compiling needs at least 2 qubits")
    slots = [(i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)]
    slots += [(i, n_qubits - 1 - i) for i in range(n_qubits // 2)]
    return slots


def brickwall_layout(n_qubits: int, n_gates: int) -> Layout:
    """Alternating nearest-neighbour layers, truncated to ``n_gates`` slots."""
    slots: Layout = []
    layer = 0
    while len(slots) < n_gates:
        start = layer % 2
        for qubit in range(start, n_qubits - 1, 2):
            slots.append((qubit, qubit + 1))
            if len(slots) == n_gates:
                break
        layer += 1
    return slots


def build_layout(name: str, n_qubits: int) -> Layout:
    """Layout by name: ``qft`` or ``brickwall`` (same gate count as ``qft``)."""
    if name == "qft":
        return qft_layout(n_qubits)
    if name == "brickwall":
        return brickwall_layout(n_qubits, len(qft_layout(n_qubits)))
    raise ValueError(f"Unknown layout {name!r}; expected 'qft' or 'brickwall'")


def _hadamard() -> torch.Tensor:
    return torch.tensor([[1, 1], [1, -1]], dtype=torch.complex128) / math.sqrt(2)


def textbook_qft_gates(n_qubits: int) -> list[torch.Tensor]:
    """Exact ``4 x 4`` gates for :func:`qft_layout` whose product is the QFT.

    Big-endian circuit: for each qubit ``i`` apply ``H_i`` and then
    controlled phases ``diag(1, 1, 1, exp(2 pi i / 2**(j - i + 1)))`` with
    every later qubit ``j``; finally reverse the qubit order with swaps.
    """
    identity = torch.eye(2, dtype=torch.complex128)
    hadamard = _hadamard()
    gates = []
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            phase = 2 * math.pi / 2 ** (j - i + 1)
            gate = torch.diag(
                torch.tensor(
                    [1, 1, 1, complex(math.cos(phase), math.sin(phase))],
                    dtype=torch.complex128,
                )
            )
            if j == i + 1:
                gate = gate @ torch.kron(hadamard, identity)
            if i == n_qubits - 2 and j == n_qubits - 1:
                gate = torch.kron(identity, hadamard) @ gate
            gates.append(gate)
    swap = torch.tensor(
        [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=torch.complex128
    )
    gates += [swap.clone() for _ in range(n_qubits // 2)]
    return gates


def haar_unitary(rng: np.random.Generator, dimension: int = 4) -> torch.Tensor:
    """Haar-random unitary via QR of a complex Gaussian matrix."""
    matrix = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(
        size=(dimension, dimension)
    )
    q, r = np.linalg.qr(matrix)
    q = q * (np.diag(r) / np.abs(np.diag(r)))
    return torch.from_numpy(q)


def perturb_gate(
    gate: torch.Tensor, epsilon: float, rng: np.random.Generator
) -> torch.Tensor:
    """``u' = u exp(i delta h)`` with ``||u - u'||_2 = epsilon`` (Methods).

    ``h`` is a random Hermitian (GUE) matrix; the spectral norm is our declared
    reading of the paper's unspecified norm. ``||u - u'|| = max_k |1 -
    exp(i delta lambda_k)| = 2 sin(delta max|lambda_k| / 2)``.
    """
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    hermitian = torch.from_numpy((matrix + matrix.conj().T) / 2)
    largest = float(torch.linalg.eigvalsh(hermitian).abs().max())
    delta = 2 * math.asin(epsilon / 2) / largest
    return gate @ torch.linalg.matrix_exp(1j * delta * hermitian)


def apply_circuit(
    states: torch.Tensor, gates: list[torch.Tensor], layout: Layout
) -> torch.Tensor:
    """Apply the circuit to tensor states ``(batch, 2, ..., 2)``."""
    for gate, (qubit_a, qubit_b) in zip(gates, layout):
        states = apply_two_qubit_gate(states, gate, qubit_a, qubit_b)
    return states


def mean_infidelity(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    gates: list[torch.Tensor],
    layout: Layout,
) -> float:
    """``1 - mean_i |<phi_i| V psi_i>|^2`` for flat input/target states."""
    return float(1.0 - (_overlaps(inputs, targets, gates, layout).abs() ** 2).mean())


def summed_overlap_infidelity(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    gates: list[torch.Tensor],
    layout: Layout,
) -> float:
    """``1 - |mean_i <phi_i| V psi_i>|^2`` (phase-sensitive objective)."""
    return float(1.0 - _overlaps(inputs, targets, gates, layout).mean().abs() ** 2)


OBJECTIVES = {
    "phase_blind": mean_infidelity,
    "phase_sensitive": summed_overlap_infidelity,
}


def _overlaps(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    gates: list[torch.Tensor],
    layout: Layout,
) -> torch.Tensor:
    n_qubits = int(round(math.log2(inputs.shape[1])))
    outputs = to_flat_state(
        apply_circuit(to_tensor_state(inputs, n_qubits), gates, layout)
    )
    return (targets.conj() * outputs).sum(dim=1)


def qfactor_sweep(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    gates: list[torch.Tensor],
    layout: Layout,
    *,
    objective: str,
) -> list[torch.Tensor]:
    """One left-to-right qFactor sweep over all gates (see module docstring).

    ``objective`` is ``phase_blind`` (rephase every target first) or
    ``phase_sensitive`` (keep the targets' phases). Memory stays at a
    constant number of state batches: the backward states are built once by
    applying every adjoint gate to the targets and then peeled one gate at a
    time.
    """
    if objective not in OBJECTIVES:
        raise ValueError(
            f"Unknown objective {objective!r}; expected {sorted(OBJECTIVES)}"
        )
    n_qubits = int(round(math.log2(inputs.shape[1])))
    forward = to_tensor_state(inputs, n_qubits)
    if objective == "phase_blind":
        overlaps = _overlaps(inputs, targets, gates, layout)
        rephased_targets = targets * torch.exp(1j * torch.angle(overlaps)).unsqueeze(1)
    else:
        rephased_targets = targets
    backward = to_tensor_state(rephased_targets, n_qubits)
    for gate, (qubit_a, qubit_b) in reversed(list(zip(gates[1:], layout[1:]))):
        backward = apply_two_qubit_gate(backward, gate.conj().T, qubit_a, qubit_b)
    updated = list(gates)
    for index, (qubit_a, qubit_b) in enumerate(layout):
        environment = two_qubit_environment(forward, backward, qubit_a, qubit_b)
        left, _, right_adjoint = torch.linalg.svd(environment)
        updated[index] = right_adjoint.conj().T @ left.conj().T
        forward = apply_two_qubit_gate(forward, updated[index], qubit_a, qubit_b)
        if index + 1 < len(layout):
            next_a, next_b = layout[index + 1]
            backward = apply_two_qubit_gate(backward, gates[index + 1], next_a, next_b)
    return updated


def frobenius_distance_to_qft(
    gates: list[torch.Tensor], layout: Layout, n_qubits: int
) -> float:
    """Phase-optimal ``min_phi ||U - exp(i phi) V||_F^2 = 2 d - 2 |Tr(U^dag V)|``.

    Builds ``V`` column by column, so it is only used for small ``n``.
    """
    dimension = 2**n_qubits
    basis = torch.eye(dimension, dtype=torch.complex128)
    circuit_matrix = to_flat_state(
        apply_circuit(to_tensor_state(basis, n_qubits), gates, layout)
    ).T
    trace = torch.trace(expected_qft_matrix(n_qubits).conj().T @ circuit_matrix)
    return float(2 * dimension - 2 * trace.abs())


def gate_changes(
    initial_gates: list[torch.Tensor], final_gates: list[torch.Tensor]
) -> list[float]:
    """Diamond distance ``Delta_t`` of every gate from its initialization."""
    return [
        unitary_channel_diamond_distance(start, end)
        for start, end in zip(initial_gates, final_gates)
    ]


class HermitianGenerators(torch.nn.Module):
    """Gates ``G_t = G_t^0 exp(i H_t)`` with trainable Hermitian ``H_t``."""

    def __init__(self, initial_gates: list[torch.Tensor]) -> None:
        super().__init__()
        self.register_buffer("base", torch.stack(initial_gates))
        self.real_part = torch.nn.Parameter(
            torch.zeros(len(initial_gates), 4, 4, dtype=torch.float64)
        )
        self.imag_part = torch.nn.Parameter(
            torch.zeros(len(initial_gates), 4, 4, dtype=torch.float64)
        )

    def gates(self) -> list[torch.Tensor]:
        """Current gate matrices."""
        generator = torch.complex(self.real_part, self.imag_part)
        hermitian = (generator + generator.conj().transpose(1, 2)) / 2
        return list(self.base @ torch.linalg.matrix_exp(1j * hermitian))
