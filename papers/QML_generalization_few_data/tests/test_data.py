"""Data loader checks (specs D1-D3)."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from common import load_project_defaults
from lib.data import (
    build_dataloader,
    compiling_input_states,
    expected_qft_matrix,
    qft_apply,
    random_mps_states,
)


def _small_phase_cfg():
    cfg = copy.deepcopy(load_project_defaults())
    cfg["data"].update(n_train=5, n_validation=6, n_test=7, eval_batch_size=4)
    return cfg


def test_phase_train_batch_shape():
    loader = build_dataloader(_small_phase_cfg(), split="train")
    states, labels, j1, j2, gaps = next(iter(loader))
    assert states.shape == (5, 256) and states.dtype == torch.float64
    assert labels.shape == (5,) and set(labels.tolist()) <= {0, 1, 2, 3}
    assert torch.allclose(states.norm(dim=1), torch.ones(5, dtype=torch.float64))


def test_phase_test_split_streams_in_chunks_and_is_seed_independent():
    cfg = _small_phase_cfg()
    batches = [batch[0].shape[0] for batch in build_dataloader(cfg, "test")]
    assert batches == [4, 3]
    other = copy.deepcopy(cfg)
    other["seed"] = 99
    first = build_dataloader(cfg, "test").dataset
    second = build_dataloader(other, "test").dataset
    assert np.array_equal(first.j1, second.j1)
    assert not np.array_equal(
        build_dataloader(cfg, "train").dataset.j1,
        build_dataloader(other, "train").dataset.j1,
    )


@pytest.mark.parametrize("n_qubits", [2, 3, 5])
def test_qft_matches_dense_matrix(n_qubits):
    states = compiling_input_states(np.random.default_rng(1), "haar", n_qubits, 4)
    expected = states @ expected_qft_matrix(n_qubits).T
    assert torch.allclose(qft_apply(states), expected, atol=1e-12)
    unitary = expected_qft_matrix(n_qubits)
    assert torch.allclose(
        unitary.conj().T @ unitary,
        torch.eye(2**n_qubits, dtype=torch.complex128),
        atol=1e-12,
    )


def test_computational_basis_states_are_distinct():
    states = compiling_input_states(
        np.random.default_rng(2), "computational_basis", 4, 16
    )
    assert torch.equal(states.abs().sum(dim=0), torch.ones(16, dtype=torch.float64))


def test_haar_overlap_statistics():
    states = compiling_input_states(np.random.default_rng(3), "haar", 6, 400)
    overlaps = ((states[:200].conj() * states[200:]).sum(dim=1).abs() ** 2).mean()
    assert float(overlaps) == pytest.approx(1 / 64, rel=0.25)


@pytest.mark.parametrize("bond_dimension", [2, 3])
def test_random_mps_schmidt_rank(bond_dimension):
    states = random_mps_states(np.random.default_rng(4), 7, 3, bond_dimension)
    assert np.allclose(np.linalg.norm(states, axis=1), 1.0)
    for state in states:
        for cut in range(1, 7):
            singular = np.linalg.svd(state.reshape(2**cut, -1), compute_uv=False)
            assert int((singular > 1e-10).sum()) <= bond_dimension


def test_compiling_train_batch_shape():
    cfg = copy.deepcopy(load_project_defaults())
    cfg["experiment"]["name"] = "compile"
    cfg["data"].update(
        n_qubits=4,
        n_train=3,
        n_test=5,
        train_distribution="computational_basis",
        test_distribution="haar",
    )
    inputs, targets = next(iter(build_dataloader(cfg, "train")))
    assert inputs.shape == (3, 16) and targets.shape == (3, 16)
    assert torch.allclose(targets, qft_apply(inputs))


def test_ground_state_cache_matches_direct_computation(tmp_path):
    from utils.build_ground_state_cache import main as build_cache

    cfg = _small_phase_cfg()
    cfg["data"]["n_test"] = 6
    build_cache(
        [
            "--config",
            "configs/defaults.json",
            "--split",
            "test",
            "--workers",
            "2",
            "--data-root",
            str(tmp_path),
        ]
    )
    cfg["data_root"] = str(tmp_path)
    direct = next(iter(build_dataloader(cfg, "test")))
    cached_cfg = copy.deepcopy(cfg)
    cached_cfg["data"]["ground_state_cache"] = True
    cached = next(iter(build_dataloader(cached_cfg, "test")))
    assert torch.equal(direct[0], cached[0]) and torch.equal(direct[1], cached[1])
    assert torch.allclose(direct[4], cached[4])


def test_ground_state_cache_rejects_missing_or_mismatched(tmp_path):
    cfg = _small_phase_cfg()
    cfg["data_root"] = str(tmp_path)
    cfg["data"]["ground_state_cache"] = True
    with pytest.raises(FileNotFoundError, match="build_ground_state_cache"):
        build_dataloader(cfg, "validation")
