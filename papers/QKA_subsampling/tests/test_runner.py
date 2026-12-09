"""End-to-end runner runs on tiny settings write the logging-contract artifacts."""

from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
from common import PROJECT_DIR, REPO_ROOT, load_runtime_ready_config

from runtime_lib.config import deep_update


def _config(**overrides):
    cfg = load_runtime_ready_config()
    cfg["data_root"] = str(REPO_ROOT / "data")
    return deep_update(deepcopy(cfg), overrides)


def test_qka_run_writes_artifacts_and_controls(tmp_path):
    from lib.runner import train_and_evaluate

    cfg = _config(
        training={"optimizer_options": {"maxiter": 3}},
        evaluation={"trajectory_eval_every": 2},
    )
    metrics = train_and_evaluate(cfg, tmp_path)
    for name in (
        "run_status.json",
        "config_snapshot.json",
        "metrics.json",
        "iterations.csv",
        "trajectory.npz",
        "trajectory_eval.csv",
    ):
        assert (tmp_path / name).is_file(), name
    status = json.loads((tmp_path / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    training = metrics["training"]
    # SPSA with Qiskit's callback: 3 loss evaluations per iteration on 1 sub-kernel of k=8.
    assert training["evaluations_total"] == 3 * 3
    assert training["queries_offdiag_total"] == 9 * 28
    assert 1 <= training["stop_iteration"] <= 3
    assert set(metrics["evaluation"]) == {
        "trained_at_stop",
        "untrained",
        "final_iterate",
        "feature_map_only",
    }
    trajectory = np.load(tmp_path / "trajectory.npz")
    assert trajectory["thetas"].shape == (3, 16)


def test_same_seed_shares_data_and_theta_init_across_cells(tmp_path):
    from lib.runner import train_and_evaluate

    first = train_and_evaluate(
        _config(training={"optimizer_options": {"maxiter": 1}}), tmp_path / "a"
    )
    second = train_and_evaluate(
        _config(
            training={"optimizer_options": {"maxiter": 1}, "subkernel_size": "full"}
        ),
        tmp_path / "b",
    )
    init_a = np.load(tmp_path / "a" / "trajectory.npz")["theta_init"]
    init_b = np.load(tmp_path / "b" / "trajectory.npz")["theta_init"]
    np.testing.assert_array_equal(init_a, init_b)
    assert first["evaluation"]["untrained"] == second["evaluation"]["untrained"]


def test_classical_grid_run(tmp_path):
    from lib.runner import train_and_evaluate

    cfg = _config(
        experiment={"name": "zz_classical_test", "kind": "classical_grid"},
        classical_grid={
            "kernels": ["linear", "rbf"],
            "c_values": [1.0],
            "gamma_values": ["scale"],
            "poly_gamma_values": ["scale"],
            "validation_fraction": 0.25,
        },
    )
    metrics = train_and_evaluate(cfg, tmp_path)
    assert metrics["classical_grid"]["num_candidates"] == 2
    assert 0.0 <= metrics["classical_grid"]["test"]["roc_auc"] <= 1.0


def test_failed_run_records_status(tmp_path):
    import pytest
    from lib.runner import train_and_evaluate

    cfg = _config(training={"optimizer": "NFT"})
    with pytest.raises(ValueError):
        train_and_evaluate(cfg, tmp_path)
    status = json.loads((tmp_path / "run_status.json").read_text())
    assert status["status"] == "FAILED" and status["error"]["type"] == "ValueError"
    assert PROJECT_DIR.is_dir()
