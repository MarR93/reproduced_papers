"""Spec D1 checks: Hamiltonian, ground states, phase labels, sampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from common import REPO_ROOT
from lib.data import reference_label_dir
from lib.hamiltonian import (
    cluster_hamiltonian,
    distance_to_boundary,
    ground_state,
    phase_label,
    phase_labels,
    sample_couplings,
)


def test_hamiltonian_is_real_symmetric():
    hamiltonian = cluster_hamiltonian(6, 0.7, -1.3).toarray()
    assert np.isrealobj(hamiltonian)
    assert np.allclose(hamiltonian, hamiltonian.T)


def test_basis_order_is_big_endian():
    # Only Z terms at J1 = J2 = 0: basis index 0b100000 has qubit 0 flipped.
    hamiltonian = cluster_hamiltonian(6, 0.0, 0.0).toarray()
    assert hamiltonian[0, 0] == pytest.approx(6.0)
    assert hamiltonian[32, 32] == pytest.approx(4.0)


@pytest.mark.parametrize(
    "couplings", [(0.5, 2.0), (-2.5, 0.3), (1.0, -3.0), (2.5, -0.5)]
)
def test_ground_state_matches_dense_diagonalization(couplings):
    state, energy, gap = ground_state(8, *couplings)
    dense = np.linalg.eigvalsh(cluster_hamiltonian(8, *couplings).toarray())
    assert state.shape == (256,)
    assert np.linalg.norm(state) == pytest.approx(1.0)
    assert energy == pytest.approx(dense[0], abs=1e-8)
    assert gap == pytest.approx(dense[1] - dense[0], abs=1e-6)


def test_ground_state_is_deterministic():
    first, _, _ = ground_state(10, 1.2, 0.4)
    second, _, _ = ground_state(10, 1.2, 0.4)
    assert np.array_equal(first, second)


def test_phase_labels_match_gilfuster_reference():
    label_dir = reference_label_dir(Path(REPO_ROOT) / "data")
    files = [
        label_dir / name
        for name in (
            "J1coef_j1j2_1000_Test_Set",
            "J2coef_j1j2_1000_Test_Set",
            "LABELS_1000_Test_Set",
        )
    ]
    if not all(path.exists() for path in files):
        pytest.skip(
            f"Reference asset not present under {label_dir} (see LOG.md Data Acquisition Log)"
        )
    j1, j2, labels = (np.loadtxt(path).ravel() for path in files)
    assert len(labels) == 1000
    assert np.array_equal(phase_labels(j1, j2), labels.astype(int))


def test_phase_regions():
    assert phase_label(0.0, 3.0) == 0
    assert phase_label(0.0, -3.0) == 0
    assert phase_label(3.0, 0.0) == 1
    assert phase_label(-3.0, 0.0) == 2
    assert phase_label(0.0, 0.0) == 3


def test_margin_rule_and_seed_determinism():
    j1, j2 = sample_couplings(np.random.default_rng(3), 200, boundary_margin=0.5)
    assert min(distance_to_boundary(a, b) for a, b in zip(j1, j2)) >= 0.5
    again = sample_couplings(np.random.default_rng(3), 200, boundary_margin=0.5)
    assert np.array_equal(j1, again[0]) and np.array_equal(j2, again[1])


def test_uniform_class_fractions():
    j1, j2 = sample_couplings(np.random.default_rng(0), 10000)
    fractions = np.bincount(phase_labels(j1, j2), minlength=4) / 10000
    assert np.allclose(fractions, [0.45, 0.24, 0.25, 0.06], atol=0.02)
