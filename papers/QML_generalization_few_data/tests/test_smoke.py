from __future__ import annotations

import copy
import json
import os
from pathlib import Path

from common import PROJECT_DIR, load_runtime_ready_config

import runtime_lib.runtime as runtime_module
from runtime_lib import run_from_project


def test_runtime_dispatches_to_runner(monkeypatch, tmp_path):
    recorded: dict[str, Path] = {}

    def fake_import_callable(name: str):
        assert name == "lib.runner.train_and_evaluate"

        def _runner(cfg, run_dir: Path):
            recorded["cfg"] = cfg
            recorded["run_dir"] = run_dir
            (run_dir / "done.txt").write_text("ok", encoding="utf-8")

        return _runner

    monkeypatch.setattr(runtime_module, "import_callable", fake_import_callable)
    original_cwd = Path.cwd()
    try:
        run_dir = run_from_project(
            PROJECT_DIR,
            ["--n-train", "7", "--outdir", str(tmp_path)],
        )
    finally:
        os.chdir(original_cwd)
    assert recorded.get("run_dir") == run_dir
    assert recorded["cfg"]["data"]["n_train"] == 7


def _run(cfg, tmp_path):
    from lib import runner

    run_dir = tmp_path / "run_test"
    run_dir.mkdir()
    (run_dir / "config_snapshot.json").write_text(
        json.dumps({"stub": True}), encoding="utf-8"
    )
    runner.train_and_evaluate(cfg, run_dir)
    status = json.loads((run_dir / "run_status.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    return status, metrics


def test_tiny_qcnn_run_writes_evidence(tmp_path):
    cfg = copy.deepcopy(load_runtime_ready_config())
    cfg["data"].update(n_train=4, n_validation=5, n_test=6, eval_batch_size=3)
    cfg["training"].update(iterations=3, checkpoint_every=2)
    cfg["evaluation"]["shots"] = 64
    status, metrics = _run(cfg, tmp_path)
    assert status["status"] == "COMPLETED"
    assert [point["iteration"] for point in metrics["checkpoint_curve"]] == [0, 2, 3]
    assert len(metrics["gate_changes_diamond"]) == metrics["n_blocks_T"] == 5


def test_tiny_compile_run_writes_evidence(tmp_path):
    cfg = copy.deepcopy(load_runtime_ready_config())
    cfg["experiment"]["name"] = "compile"
    cfg["data"].update(
        n_qubits=3,
        n_train=4,
        n_test=4,
        train_distribution="haar",
        test_distribution="haar",
    )
    cfg["model"] = {
        "layout": "qft",
        "initialization": "near_solution",
        "perturbation_epsilon": 0.1,
    }
    cfg["training"] = {
        "optimizer": "qfactor",
        "objective": "phase_sensitive",
        "max_iterations": 5,
        "record_every": 2,
        "train_objective_tolerance": 1e-12,
        "restarts": 2,
    }
    cfg["evaluation"] = {
        "frobenius_max_qubits": 10,
        "success_frobenius_threshold": 1e-5,
    }
    status, metrics = _run(cfg, tmp_path)
    assert status["status"] == "COMPLETED"
    assert metrics["final"]["frobenius_distance_to_qft"] is not None
    assert (
        metrics["trajectory"][-1]["train_loss"]
        <= metrics["trajectory"][0]["train_loss"]
    )
    assert len(metrics["final"]["restart_final_train_objectives"]) == 2


def test_qcnn_run_writes_final_test_predictions(tmp_path):
    cfg = copy.deepcopy(load_runtime_ready_config())
    cfg["data"].update(n_train=4, n_validation=5, n_test=6, eval_batch_size=4)
    cfg["training"].update(iterations=2, checkpoint_every=1)
    cfg["evaluation"]["shots"] = 32
    _run(cfg, tmp_path)
    lines = (tmp_path / "run_test" / "test_predictions.csv").read_text().splitlines()
    assert lines[0] == "j1,j2,label,predicted,predicted_shots" and len(lines) == 7
