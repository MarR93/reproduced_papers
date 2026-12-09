"""Generalized cluster Hamiltonian, its ground states and its phase diagram.

Paper Eq. (11): ``H = sum_j (Z_j - J1 X_j X_{j+1} - J2 X_{j-1} Z_j X_{j+1})``
with periodic boundary conditions (the paper uses translation-invariant DMRG;
we use exact sparse diagonalization for ``n <= 16``).

Phase labels (read from paper Fig. 2a, analytic boundaries of Verresen et al.
2017, and checked against the 1000 labelled points of the Gil-Fuster et al.
Zenodo release):

- 0: symmetry-protected topological (I)
- 1: ferromagnetic (II), right wedge ``J1 > 0``
- 2: antiferromagnetic (III), left wedge ``J1 < 0``
- 3: trivial (IV), central diamond below ``J2 = 1``

Boundaries: the lines ``J2 = J1 - 1`` and ``J2 = -J1 - 1``, and the segment
``J2 = 1`` for ``|J1| <= 2``.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import eigsh

PHASE_NAMES = ("SPT", "ferromagnetic", "antiferromagnetic", "trivial")
PARAMETER_BOX = (-4.0, 4.0)

_PAULI_X = sparse.csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
_PAULI_Z = sparse.csr_matrix(np.array([[1.0, 0.0], [0.0, -1.0]]))
_IDENTITY = sparse.identity(2, format="csr", dtype=float)


def _pauli_string(n_qubits: int, factors: dict[int, sparse.csr_matrix]):
    """Kronecker product with qubit 0 as the most significant tensor factor."""
    operator = None
    for qubit in range(n_qubits):
        factor = factors.get(qubit, _IDENTITY)
        operator = factor if operator is None else sparse.kron(operator, factor, "csr")
    return operator


@lru_cache(maxsize=4)
def hamiltonian_terms(n_qubits: int):
    """Return the three periodic sums ``(sum Z, sum XX, sum XZX)`` as CSR matrices.

    Parameters
    ----------
    n_qubits : int
        Chain length, at least 3.

    Returns
    -------
    tuple of scipy.sparse.csr_matrix
        Real symmetric ``2**n x 2**n`` matrices.
    """
    if n_qubits < 3:
        raise ValueError("The cluster Hamiltonian needs at least 3 qubits")
    sum_z = sum(_pauli_string(n_qubits, {j: _PAULI_Z}) for j in range(n_qubits))
    sum_xx = sum(
        _pauli_string(n_qubits, {j: _PAULI_X, (j + 1) % n_qubits: _PAULI_X})
        for j in range(n_qubits)
    )
    sum_xzx = sum(
        _pauli_string(
            n_qubits,
            {(j - 1) % n_qubits: _PAULI_X, j: _PAULI_Z, (j + 1) % n_qubits: _PAULI_X},
        )
        for j in range(n_qubits)
    )
    return sum_z.tocsr(), sum_xx.tocsr(), sum_xzx.tocsr()


def cluster_hamiltonian(n_qubits: int, j1: float, j2: float):
    """Sparse Hamiltonian of Eq. (11) for couplings ``(J1, J2)``."""
    sum_z, sum_xx, sum_xzx = hamiltonian_terms(n_qubits)
    return (sum_z - j1 * sum_xx - j2 * sum_xzx).tocsr()


def ground_state(
    n_qubits: int, j1: float, j2: float, *, compute_gap: bool = True, tol: float = 1e-10
) -> tuple[np.ndarray, float, float]:
    """Lowest eigenvector of Eq. (11) by sparse Lanczos.

    Parameters
    ----------
    n_qubits : int
        Chain length.
    j1, j2 : float
        Couplings.
    compute_gap : bool
        Also compute the first excited energy (about 1.5x the Lanczos cost
        at n = 16). Default value is True.
    tol : float
        Lanczos tolerance. Default value is 1e-10.

    Returns
    -------
    state : numpy.ndarray
        Real unit vector of length ``2**n_qubits`` (H is real symmetric). The
        sign is fixed so that the largest-magnitude amplitude is positive.
    energy : float
        Ground-state energy.
    gap : float
        ``E1 - E0`` (``nan`` when ``compute_gap`` is False); tiny gaps flag the near-degenerate ground spaces of the
        symmetry-broken phases, where the returned vector is one arbitrary
        member of that space.
    """
    hamiltonian = cluster_hamiltonian(n_qubits, j1, j2)
    if 2**n_qubits <= 64:
        values, vectors = np.linalg.eigh(hamiltonian.toarray())
    else:
        # Fixed-seed random start vector: deterministic, and (unlike a uniform
        # vector) not confined to one translation / parity symmetry sector, so
        # Lanczos finds the true ground state and its near-degenerate partner.
        start = np.random.default_rng(20211109).normal(size=2**n_qubits)
        n_eigenpairs = 2 if compute_gap else 1
        values, vectors = eigsh(
            hamiltonian, k=n_eigenpairs, which="SA", tol=tol, v0=start
        )
        order = np.argsort(values)
        values, vectors = values[order], vectors[:, order]
    state = vectors[:, 0]
    state = state / np.linalg.norm(state)
    if state[np.argmax(np.abs(state))] < 0:
        state = -state
    gap = float(values[1] - values[0]) if compute_gap else float("nan")
    return state, float(values[0]), gap


def phase_label(j1: float, j2: float) -> int:
    """Phase index (see module docstring) of the point ``(J1, J2)``."""
    if j2 <= -abs(j1) - 1.0:
        return 0
    if j2 >= 1.0 and j2 >= abs(j1) - 1.0:
        return 0
    if j2 >= abs(j1) - 1.0:
        return 3
    return 1 if j1 > 0 else 2


def phase_labels(j1: np.ndarray, j2: np.ndarray) -> np.ndarray:
    """Vectorized :func:`phase_label`."""
    return np.array([phase_label(a, b) for a, b in zip(j1, j2)], dtype=np.int64)


def distance_to_boundary(j1: float, j2: float) -> float:
    """Euclidean distance from ``(J1, J2)`` to the nearest phase boundary.

    Boundaries are the full lines ``J2 = J1 - 1`` and ``J2 = -J1 - 1`` and the
    segment ``J2 = 1, |J1| <= 2``.
    """
    distance_line_up = abs(j2 - j1 + 1.0) / np.sqrt(2.0)
    distance_line_down = abs(j2 + j1 + 1.0) / np.sqrt(2.0)
    clamped_j1 = min(max(j1, -2.0), 2.0)
    distance_segment = float(np.hypot(j1 - clamped_j1, j2 - 1.0))
    return float(min(distance_line_up, distance_line_down, distance_segment))


def sample_couplings(
    rng: np.random.Generator, count: int, *, boundary_margin: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``count`` points uniformly in the parameter box.

    Points closer than ``boundary_margin`` to a phase boundary are rejected
    (paper: training points are "chosen to be away from phase transition
    lines"; the margin value is our declared assumption).

    Parameters
    ----------
    rng : numpy.random.Generator
        Random generator.
    count : int
        Number of points.
    boundary_margin : float
        Minimum distance to a boundary. Default value is 0.0 (no rejection).

    Returns
    -------
    tuple of numpy.ndarray
        Arrays ``J1`` and ``J2`` of length ``count``.
    """
    low, high = PARAMETER_BOX
    j1_values, j2_values = [], []
    while len(j1_values) < count:
        j1, j2 = rng.uniform(low, high, size=2)
        if boundary_margin > 0 and distance_to_boundary(j1, j2) < boundary_margin:
            continue
        j1_values.append(float(j1))
        j2_values.append(float(j2))
    return np.array(j1_values), np.array(j2_values)
