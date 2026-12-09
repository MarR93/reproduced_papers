"""Vectorised statevector simulation of the paper's ansatze and feature maps.

The paper's trainable fidelity kernel is

    K(x, x'; theta) = |<psi(theta, x) | psi(theta, x')>|^2,
    |psi(theta, x)> = U_phi(x) U(theta) |0...0>,

so the ansatz state ``|a(theta)> = U(theta)|0>`` does not depend on the data
and is computed once per parameter vector. Only the feature map is applied
per sample, batched over samples. Every circuit here is checked against the
corresponding Qiskit circuit in ``tests/test_circuits_vs_qiskit.py``.

Basis ordering follows Qiskit (little-endian): qubit ``q`` is bit ``q`` of the
basis-state index, so the state array of ``n`` qubits reshaped to
``(batch, 2**(n-1-q), 2, 2**q)`` exposes qubit ``q`` on axis 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SQRT_HALF = 1.0 / np.sqrt(2.0)

# Heavy-hex-like entangler of the 7-qubit Coset LCE problem, copied from the
# authors' IEEE2024 tutorial (``entangler_map``).
COSET_ENTANGLER_MAP = ((0, 2), (3, 4), (2, 5), (1, 4), (2, 3), (4, 6))


# ---------------------------------------------------------------------------
# Low-level batched gate application
# ---------------------------------------------------------------------------


def _qubit_view(states: np.ndarray, num_qubits: int, qubit: int) -> np.ndarray:
    batch = states.shape[0]
    return states.reshape(batch, 2 ** (num_qubits - 1 - qubit), 2, 2**qubit)


def apply_single_qubit_gate(
    states: np.ndarray, gate: np.ndarray, qubit: int, num_qubits: int
) -> np.ndarray:
    """Apply a single-qubit gate to every state in a batch.

    Parameters
    ----------
    states : numpy.ndarray
        Complex array of shape ``(batch, 2**num_qubits)``.
    gate : numpy.ndarray
        Either one ``(2, 2)`` matrix shared by the batch or a per-sample stack
        of shape ``(batch, 2, 2)``.
    qubit : int
        Target qubit (little-endian index).
    num_qubits : int
        Number of qubits.

    Returns
    -------
    numpy.ndarray
        New array of shape ``(batch, 2**num_qubits)``.
    """
    view = _qubit_view(states, num_qubits, qubit)
    if gate.ndim == 2:
        out = np.einsum("ij,bajc->baic", gate, view)
    else:
        out = np.einsum("bij,bajc->baic", gate, view)
    return out.reshape(states.shape)


def apply_cx(
    states: np.ndarray, control: int, target: int, num_qubits: int
) -> np.ndarray:
    """Apply CNOT(control -> target) to a batch of states."""
    indices = np.arange(2**num_qubits)
    control_set = (indices >> control) & 1
    permutation = np.where(control_set == 1, indices ^ (1 << target), indices)
    return states[:, permutation]


def apply_hadamard_all(states: np.ndarray, num_qubits: int) -> np.ndarray:
    """Apply ``H`` to every qubit (fast Walsh-Hadamard transform)."""
    out = states
    for qubit in range(num_qubits):
        view = _qubit_view(out, num_qubits, qubit)
        zero, one = view[:, :, 0, :], view[:, :, 1, :]
        out = np.stack(((zero + one), (zero - one)), axis=2).reshape(states.shape)
        out = out * SQRT_HALF
    return out


def basis_bits(num_qubits: int) -> np.ndarray:
    """Return the ``(2**n, n)`` 0/1 bit table of the computational basis."""
    indices = np.arange(2**num_qubits)
    return ((indices[:, None] >> np.arange(num_qubits)[None, :]) & 1).astype(np.int8)


def rx_matrix(angle: np.ndarray) -> np.ndarray:
    """``RX(angle)`` for a scalar or an array of angles (stacked on axis 0)."""
    angle = np.asarray(angle, dtype=float)
    cos, sin = np.cos(angle / 2), np.sin(angle / 2)
    return np.stack(
        (np.stack((cos, -1j * sin), -1), np.stack((-1j * sin, cos), -1)), -2
    )


def ry_matrix(angle: np.ndarray) -> np.ndarray:
    """``RY(angle)`` for a scalar or an array of angles."""
    angle = np.asarray(angle, dtype=float)
    cos, sin = np.cos(angle / 2), np.sin(angle / 2)
    return np.stack((np.stack((cos, -sin), -1), np.stack((sin, cos), -1)), -2).astype(
        complex
    )


def rz_matrix(angle: np.ndarray) -> np.ndarray:
    """``RZ(angle)`` for a scalar or an array of angles."""
    angle = np.asarray(angle, dtype=float)
    zero = np.zeros_like(angle)
    return np.stack(
        (
            np.stack((np.exp(-0.5j * angle), zero), -1),
            np.stack((zero, np.exp(0.5j * angle)), -1),
        ),
        -2,
    )


# ---------------------------------------------------------------------------
# Trainable ansatze U(theta)
# ---------------------------------------------------------------------------


def reverse_linear_pairs(num_qubits: int) -> list[tuple[int, int]]:
    """Qiskit's ``reverse_linear`` entanglement: CX(i, i+1) for i = n-2, ..., 0."""
    return [(i, i + 1) for i in range(num_qubits - 2, -1, -1)]


@dataclass(frozen=True)
class Ansatz:
    """Hardware-efficient (``EfficientSU2``) or ``RealAmplitudes`` ansatz.

    Matches Qiskit's ``efficient_su2(n, reps)`` (RY then RZ rotation layers)
    and ``real_amplitudes(n, reps)`` (RY layers), both with the default
    ``reverse_linear`` CX entanglement and a final rotation layer. Parameter
    ``k`` of a rotation layer acts on qubit ``k mod n``; layers are ordered as
    in Qiskit, so a parameter vector is interchangeable with Qiskit's.

    Parameters
    ----------
    name : str
        ``"HE"`` (EfficientSU2) or ``"RA"`` (RealAmplitudes).
    num_qubits : int
        Number of qubits.
    reps : int
        Number of entangling repetitions (Qiskit default 3).
    """

    name: str
    num_qubits: int
    reps: int

    def __post_init__(self) -> None:
        if self.name not in ("HE", "RA"):
            raise ValueError(f"Unknown ansatz {self.name!r}; expected 'HE' or 'RA'")

    @property
    def gates_per_layer(self) -> tuple[str, ...]:
        return ("ry", "rz") if self.name == "HE" else ("ry",)

    @property
    def num_parameters(self) -> int:
        return len(self.gates_per_layer) * self.num_qubits * (self.reps + 1)

    def state(self, theta: np.ndarray, dtype=np.complex128) -> np.ndarray:
        """Return ``U(theta)|0...0>`` as a ``(2**n,)`` vector."""
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (self.num_parameters,):
            raise ValueError(
                f"{self.name} ansatz on {self.num_qubits} qubits with reps={self.reps} "
                f"needs {self.num_parameters} parameters, got shape {theta.shape}"
            )
        n = self.num_qubits
        state = np.zeros((1, 2**n), dtype=dtype)
        state[0, 0] = 1.0
        cursor = 0
        for layer in range(self.reps + 1):
            for gate_name in self.gates_per_layer:
                builder = ry_matrix if gate_name == "ry" else rz_matrix
                for qubit in range(n):
                    state = apply_single_qubit_gate(
                        state, builder(theta[cursor]), qubit, n
                    )
                    cursor += 1
            if layer < self.reps:
                for control, target in reverse_linear_pairs(n):
                    state = apply_cx(state, control, target, n)
        return state[0]


class IdentityAnsatz:
    """No trainable layer: ``|a> = |0...0>`` (the "QFK without QKA" control)."""

    name = "none"
    num_parameters = 0

    def __init__(self, num_qubits: int):
        self.num_qubits = num_qubits

    def state(self, theta: np.ndarray, dtype=np.complex128) -> np.ndarray:
        state = np.zeros(2**self.num_qubits, dtype=dtype)
        state[0] = 1.0
        return state


# ---------------------------------------------------------------------------
# Data feature maps U_phi(x)
# ---------------------------------------------------------------------------


class ZZFeatureMap:
    """Qiskit ``zz_feature_map(n, reps, entanglement="full")``.

    Each repetition is ``H^n`` followed by the diagonal
    ``exp(i [sum_j 2 x_j b_j + sum_{j<l} 2 (pi - x_j)(pi - x_l) (b_j XOR b_l)])``
    (the ``P`` and ``CX-P-CX`` blocks of Qiskit's circuit, with the default
    data map ``phi(x_j, x_l) = (pi - x_j)(pi - x_l)``).
    """

    def __init__(self, num_qubits: int, reps: int):
        self.num_qubits = num_qubits
        self.reps = reps
        self._bits = basis_bits(num_qubits).astype(float)

    def prepare(self, features: np.ndarray, dtype=np.complex128) -> np.ndarray:
        """Return the per-sample diagonal phases, shape ``(m, 2**n)``."""
        features = np.asarray(features, dtype=float)
        if features.shape[1] != self.num_qubits:
            raise ValueError(
                f"ZZ feature map expects {self.num_qubits} features, got {features.shape[1]}"
            )
        bits = self._bits
        phase = 2.0 * features @ bits.T
        for j in range(self.num_qubits):
            for k in range(j + 1, self.num_qubits):
                parity = np.abs(bits[:, j] - bits[:, k])
                coefficient = 2.0 * (np.pi - features[:, j]) * (np.pi - features[:, k])
                phase += coefficient[:, None] * parity[None, :]
        return np.exp(1j * phase).astype(dtype)

    def apply(self, prepared: np.ndarray, base_state: np.ndarray) -> np.ndarray:
        n = self.num_qubits
        states = apply_hadamard_all(base_state[None, :], n) * prepared
        for _ in range(self.reps - 1):
            states = apply_hadamard_all(states, n) * prepared
        return states


class IQPFeatureMap:
    """IQP-inspired map of the paper's BRACS experiments (Sec. 3.2).

    ``U_IQP(x) = U_Z(x) H^n U_Z(x) H^n`` with
    ``U_Z(x) = exp(i [c sum_j x_j Z_j + c^2 sum_{j<l} x_j x_l Z_j Z_l])``.
    The paper writes the exponent without ``i`` and with ``sum_{j,j'}``; the
    ``j = j'`` terms are a global phase and the unitary needs the ``i``
    (Q-IQP in LOG.md). Bandwidth ``c = 2/n`` follows the paper.
    """

    def __init__(self, num_qubits: int, bandwidth: float):
        self.num_qubits = num_qubits
        self.bandwidth = bandwidth
        self._z_signs = 1.0 - 2.0 * basis_bits(num_qubits).astype(float)

    def prepare(self, features: np.ndarray, dtype=np.complex128) -> np.ndarray:
        features = np.asarray(features, dtype=float)
        if features.shape[1] != self.num_qubits:
            raise ValueError(
                f"IQP feature map expects {self.num_qubits} features, got {features.shape[1]}"
            )
        c = self.bandwidth
        signs = self._z_signs
        phase = c * features @ signs.T
        for j in range(self.num_qubits):
            for k in range(j + 1, self.num_qubits):
                zz = signs[:, j] * signs[:, k]
                phase += (
                    (c**2) * (features[:, j] * features[:, k])[:, None] * zz[None, :]
                )
        return np.exp(1j * phase).astype(dtype)

    def apply(self, prepared: np.ndarray, base_state: np.ndarray) -> np.ndarray:
        n = self.num_qubits
        states = apply_hadamard_all(base_state[None, :], n) * prepared
        return apply_hadamard_all(states, n) * prepared


class CovariantFeatureMap:
    """Covariant feature map of the Coset LCE problem, without trainable layer.

    Matches the authors' ``CovariantFeatureMap(include_training_parameters=False)``:
    a fixed CZ layer on ``entangler_map`` followed, on each qubit ``i``, by
    ``RZ(-2 x_{2i+1})`` then ``RX(-2 x_{2i})``. The CZ layer is data
    independent, so it is folded into the base state (``prepare_base``).
    """

    def __init__(self, num_qubits: int, entangler_map=COSET_ENTANGLER_MAP):
        self.num_qubits = num_qubits
        self.entangler_map = tuple(tuple(pair) for pair in entangler_map)
        bits = basis_bits(num_qubits)
        cz_sign = np.ones(2**num_qubits)
        for a, b in self.entangler_map:
            cz_sign *= np.where((bits[:, a] & bits[:, b]) == 1, -1.0, 1.0)
        self._cz_sign = cz_sign

    def prepare_base(self, ansatz_state: np.ndarray) -> np.ndarray:
        return ansatz_state * self._cz_sign

    def prepare(self, features: np.ndarray, dtype=np.complex128) -> np.ndarray:
        """Return per-sample, per-qubit 2x2 unitaries, shape ``(m, n, 2, 2)``."""
        features = np.asarray(features, dtype=float)
        if features.shape[1] != 2 * self.num_qubits:
            raise ValueError(
                f"Covariant map expects {2 * self.num_qubits} features, got {features.shape[1]}"
            )
        rz = rz_matrix(-2.0 * features[:, 1::2])
        rx = rx_matrix(-2.0 * features[:, 0::2])
        return np.einsum("mqij,mqjk->mqik", rx, rz).astype(dtype)

    def apply(self, prepared: np.ndarray, base_state: np.ndarray) -> np.ndarray:
        n = self.num_qubits
        states = np.broadcast_to(
            self.prepare_base(base_state), (prepared.shape[0], 2**n)
        ).copy()
        for qubit in range(n):
            states = apply_single_qubit_gate(states, prepared[:, qubit], qubit, n)
        return states


# ---------------------------------------------------------------------------
# Fidelity kernel
# ---------------------------------------------------------------------------


class FidelityKernel:
    """Trainable fidelity kernel ``|<a|U_phi(x)^dag U_phi(x')|a>|^2``.

    Parameters
    ----------
    feature_map : ZZFeatureMap | IQPFeatureMap | CovariantFeatureMap
        Data-encoding map with ``prepare`` and ``apply`` methods.
    ansatz : Ansatz | IdentityAnsatz
        Trainable layer applied before the feature map.
    dtype : numpy dtype
        Complex dtype of the statevectors. Default value is ``numpy.complex128``.
    """

    def __init__(self, feature_map, ansatz, dtype=np.complex128):
        if feature_map.num_qubits != ansatz.num_qubits:
            raise ValueError("feature map and ansatz act on different qubit counts")
        self.feature_map = feature_map
        self.ansatz = ansatz
        self.dtype = dtype

    @property
    def num_parameters(self) -> int:
        return self.ansatz.num_parameters

    def prepare(self, features: np.ndarray) -> np.ndarray:
        """Precompute the data-dependent part of the feature map."""
        return self.feature_map.prepare(features, dtype=self.dtype)

    def states(self, prepared: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Return ``|psi(theta, x)>`` for every prepared sample, shape ``(m, 2**n)``."""
        base_state = self.ansatz.state(theta, dtype=self.dtype)
        return self.feature_map.apply(prepared, base_state)

    def matrix(
        self,
        prepared_rows: np.ndarray,
        theta: np.ndarray,
        prepared_columns: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return the kernel matrix between two prepared sample sets.

        With ``prepared_columns=None`` the symmetric train kernel is returned
        with its diagonal set exactly to 1 (fidelity of a state with itself).
        """
        rows = self.states(prepared_rows, theta)
        if prepared_columns is None:
            kernel = np.abs(rows.conj() @ rows.T) ** 2
            np.fill_diagonal(kernel, 1.0)
            return kernel
        columns = self.states(prepared_columns, theta)
        return np.abs(rows.conj() @ columns.T) ** 2


def build_feature_map(name: str, num_qubits: int, options: dict):
    """Instantiate a feature map from its config name.

    Parameters
    ----------
    name : str
        ``"zz"``, ``"covariant"`` or ``"iqp"``.
    num_qubits : int
        Number of qubits.
    options : dict
        ``zz`` needs ``reps``; ``iqp`` needs ``bandwidth`` (a float, or the
        string ``"2/n"`` for the paper's ``c = 2/n``).

    Raises
    ------
    ValueError
        If the name is unknown or a required option is missing.
    """
    if name == "zz":
        return ZZFeatureMap(num_qubits, reps=int(options["reps"]))
    if name == "covariant":
        return CovariantFeatureMap(num_qubits)
    if name == "iqp":
        bandwidth = options["bandwidth"]
        if bandwidth == "2/n":
            bandwidth = 2.0 / num_qubits
        return IQPFeatureMap(num_qubits, bandwidth=float(bandwidth))
    raise ValueError(f"Unknown feature map {name!r}; expected zz, covariant or iqp")


def build_ansatz(name: str, num_qubits: int, reps: int):
    """Instantiate ``HE``, ``RA`` or ``none`` (no trainable layer)."""
    if name == "none":
        return IdentityAnsatz(num_qubits)
    return Ansatz(name=name, num_qubits=num_qubits, reps=reps)
