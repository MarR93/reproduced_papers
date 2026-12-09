"""Quantum convolutional neural network acting directly on quantum states.

Architecture (paper Sec. II.C.1 and Methods; details the paper leaves out are
taken from the Gil-Fuster et al. 2023 code, whose QCNN "follows" Caro et al.,
see LOG.md "Reproducibility Assessment"):

- every trainable block is a general two-qubit unitary with 15 angles in the
  Vatan-Williams form (``U3 x U3``, three CNOTs with ``RZ``/``RY`` rotations,
  ``U3 x U3``);
- a convolution layer applies one shared block to neighbouring pairs of the
  active qubits on a ring: first even pairs ``(a0,a1), (a2,a3), ...`` then odd
  pairs ``(a1,a2), ..., (a_{m-1}, a0)``;
- a pooling layer applies one shared block to ``(a0,a1), (a2,a3), ...`` and
  then drops the first qubit of every pair. The paper measures that qubit and
  applies a classically conditioned unitary; by the deferred-measurement
  principle this equals a controlled unitary followed by discarding the
  qubit, which the general two-qubit pooling block contains;
- after the last pooling, one convolution block acts on the two remaining
  qubits and both are measured in the computational basis.

Dropped qubits are never touched again, so the pure ``n``-qubit state is kept
and the output distribution is the marginal of the two remaining qubits.

With shared gates the number of independently parameterized two-qubit maps is
``T = 2 L + 1`` for ``L`` pooling levels (``T = 5`` at ``n = 8``, 75 angles),
and each is reused at most ``M = n`` times (paper App. D: ``O(log n)`` maps,
each used at most ``n`` times). With ``share_gates=False`` every position
gets its own block (capacity control for Theorem 1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from .statevector import (
    apply_two_qubit_gate,
    to_tensor_state,
    two_qubit_marginal_probabilities,
)

ANGLES_PER_BLOCK = 15


@dataclass(frozen=True)
class GateSlot:
    """One application of a trainable block inside the QCNN."""

    layer: str
    block_index: int
    qubit_a: int
    qubit_b: int


def qcnn_schedule(
    n_qubits: int,
) -> tuple[list[list[tuple[int, int]]], list[str], tuple[int, int]]:
    """Qubit pairs of every QCNN layer.

    Returns
    -------
    layers : list of list of (int, int)
        Pairs acted on by each layer, in order.
    kinds : list of str
        ``"conv"`` or ``"pool"`` for each layer.
    readout : (int, int)
        The two measured qubits; outcome index ``2 * bit_0 + bit_1``.
    """
    if n_qubits < 2:
        raise ValueError("The QCNN needs at least 2 qubits")
    active = list(range(n_qubits))
    layers: list[list[tuple[int, int]]] = []
    kinds: list[str] = []
    while len(active) > 2:
        size = len(active)
        even_pairs = [(active[i], active[i + 1]) for i in range(0, size - 1, 2)]
        odd_pairs = [(active[i], active[(i + 1) % size]) for i in range(1, size, 2)]
        if size % 2 == 1:
            # On an odd ring the last odd pair would reuse active[0] twice.
            odd_pairs = [pair for pair in odd_pairs if pair[1] != active[0]]
        layers.append(even_pairs + odd_pairs)
        kinds.append("conv")
        pool_pairs = [(active[i], active[i + 1]) for i in range(0, size - 1, 2)]
        layers.append(pool_pairs)
        kinds.append("pool")
        kept = [pair[1] for pair in pool_pairs]
        if size % 2 == 1:
            kept.append(active[-1])
        active = kept
    layers.append([(active[0], active[1])])
    kinds.append("conv")
    return layers, kinds, (active[0], active[1])


def _u3(theta: torch.Tensor, phi: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    cos, sin = torch.cos(theta / 2), torch.sin(theta / 2)
    return torch.stack(
        [
            torch.stack([cos + 0j, -torch.exp(1j * lam) * sin]),
            torch.stack([torch.exp(1j * phi) * sin, torch.exp(1j * (phi + lam)) * cos]),
        ]
    )


def _ry(theta: torch.Tensor) -> torch.Tensor:
    cos, sin = torch.cos(theta / 2) + 0j, torch.sin(theta / 2) + 0j
    return torch.stack([torch.stack([cos, -sin]), torch.stack([sin, cos])])


def _rz(theta: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros((), dtype=torch.complex128, device=theta.device)
    return torch.stack(
        [
            torch.stack([torch.exp(-0.5j * theta), zero]),
            torch.stack([zero, torch.exp(0.5j * theta)]),
        ]
    )


def two_qubit_block(angles: torch.Tensor) -> torch.Tensor:
    """General two-qubit unitary from 15 angles (Vatan-Williams form).

    Parameters
    ----------
    angles : torch.Tensor
        Real tensor of shape ``(15,)``.

    Returns
    -------
    torch.Tensor
        Complex128 ``4 x 4`` unitary on ``(qubit_a, qubit_b)``, qubit_a the
        more significant bit.
    """
    device = angles.device
    identity = torch.eye(2, dtype=torch.complex128, device=device)
    cnot_b_controls_a = torch.tensor(
        [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]],
        dtype=torch.complex128,
        device=device,
    )
    cnot_a_controls_b = torch.tensor(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=torch.complex128,
        device=device,
    )
    first = torch.kron(_u3(*angles[0:3]), _u3(*angles[3:6]))
    middle = torch.kron(_rz(angles[6]), _ry(angles[7]))
    second_ry = torch.kron(identity, _ry(angles[8]))
    last = torch.kron(_u3(*angles[9:12]), _u3(*angles[12:15]))
    return (
        last
        @ cnot_b_controls_a
        @ second_ry
        @ cnot_a_controls_b
        @ middle
        @ cnot_b_controls_a
        @ first
    )


class QCNN(nn.Module):
    """QCNN mapping an ``n``-qubit state to 4 outcome probabilities.

    Parameters
    ----------
    n_qubits : int
        Number of input qubits.
    share_gates : bool
        One block per layer (paper, translation invariant) or one block per
        gate position (capacity control).
    generator : torch.Generator
        Seeded generator for the initial angles, drawn uniformly in
        ``[0, 2 pi)`` as in the reference code.
    """

    def __init__(
        self, n_qubits: int, *, share_gates: bool, generator: torch.Generator
    ) -> None:
        super().__init__()
        self.n_qubits = int(n_qubits)
        self.share_gates = bool(share_gates)
        layers, kinds, readout = qcnn_schedule(self.n_qubits)
        self.readout = readout
        self.slots: list[GateSlot] = []
        block_count = 0
        for layer_pairs, kind in zip(layers, kinds):
            if self.share_gates:
                for qubit_a, qubit_b in layer_pairs:
                    self.slots.append(GateSlot(kind, block_count, qubit_a, qubit_b))
                block_count += 1
            else:
                for qubit_a, qubit_b in layer_pairs:
                    self.slots.append(GateSlot(kind, block_count, qubit_a, qubit_b))
                    block_count += 1
        self.n_blocks = block_count
        initial = torch.rand(
            (block_count, ANGLES_PER_BLOCK), generator=generator, dtype=torch.float64
        )
        self.angles = nn.Parameter(2 * math.pi * initial)

    @property
    def max_reuse(self) -> int:
        """Largest number of times one block is applied (``M`` in the paper)."""
        counts = torch.bincount(torch.tensor([slot.block_index for slot in self.slots]))
        return int(counts.max())

    def block_unitaries(self) -> torch.Tensor:
        """All trainable blocks as a ``(T, 4, 4)`` complex tensor."""
        return torch.stack([two_qubit_block(angles) for angles in self.angles])

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """Outcome probabilities ``(batch, 4)`` for flat input states.

        Parameters
        ----------
        states : torch.Tensor
            Real or complex flat states ``(batch, 2**n_qubits)``.
        """
        blocks = self.block_unitaries()
        tensor_states = to_tensor_state(states.to(torch.complex128), self.n_qubits)
        for slot in self.slots:
            tensor_states = apply_two_qubit_gate(
                tensor_states, blocks[slot.block_index], slot.qubit_a, slot.qubit_b
            )
        return two_qubit_marginal_probabilities(tensor_states, *self.readout)


def label_probability_loss(
    probabilities: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """Paper Eq. (12): mean probability of observing the label outcome."""
    return probabilities.gather(1, labels.view(-1, 1)).squeeze(1).mean()


def predict_exact(probabilities: torch.Tensor) -> torch.Tensor:
    """Predicted phase = least probable outcome (paper Fig. 2 caption)."""
    return probabilities.argmin(dim=1)


def predict_from_shots(
    probabilities: torch.Tensor, shots: int, generator: torch.Generator
) -> torch.Tensor:
    """Predicted phase = least frequent outcome among ``shots`` samples.

    Ties go to the lowest outcome index.
    """
    clipped = probabilities.clamp_min(0.0)
    counts = torch.stack(
        [
            torch.bincount(
                torch.multinomial(
                    row / row.sum(), shots, replacement=True, generator=generator
                ),
                minlength=4,
            )
            for row in clipped
        ]
    )
    return counts.argmin(dim=1)
