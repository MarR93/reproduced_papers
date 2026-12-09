"""Runtime entry point for the QKA_subsampling reproduction (arXiv:2401.02879).

One run is one grid cell: dataset x optimiser x ansatz x (k, s) x seed
(``experiment.kind = "qka"``), or the classical-kernel baseline B5
(``experiment.kind = "classical_grid"``). Grids are launched by
``utils/run_sweep.py`` as separate runs.

Artifacts written to ``run_dir`` (public reproduction contract):

- ``run.log``: lifecycle events of the experiment-logging contract (written by
  the shared runtime's log handler);
- ``config_snapshot.json``: resolved configuration (written by the runtime,
  or here when the runner is called directly);
- ``run_status.json``: RUNNING -> COMPLETED | FAILED, provenance and hashes;
- ``metrics.json``: final metrics (stopping point, controls, query counts);
- ``iterations.csv``: per-iteration recorded loss and cumulative queries;
- ``trajectory.npz``: ``theta_init``, recorded ``thetas`` per iteration and
  ``theta_final`` (enables query-matched and queries-to-target analyses);
- ``trajectory_eval.csv``: test metrics at checkpoints, when
  ``evaluation.trajectory_eval_every > 0``.
"""

from __future__ import annotations

import csv
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from .circuits import FidelityKernel, build_ansatz, build_feature_map
from .data import load_dataset
from .evaluation import classical_kernel_grid, kernel_svc_metrics, select_svc_c
from .experiment_logging import git_state, sha256, utc_now, write_json
from .kernel_merlin import build_merlin_kernel
from .kernel_training import queries_symmetric, train_kernel

logger = logging.getLogger(__name__)

_PAPER_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _PAPER_DIR.parents[1]

# Random streams derived from the run seed (see lib/data.py, stream 0 = data).
THETA_INIT_STREAM = 1
SAMPLER_STREAM = 2
OPTIMIZER_STREAM = 3


def _complex_dtype(cfg: dict) -> type:
    from runtime_lib.dtypes import dtype_label

    label = dtype_label(cfg["dtype"])
    if label == "float64":
        return np.complex128
    if label == "float32":
        return np.complex64
    raise ValueError(
        f"dtype must be float64 or float32 for statevector simulation, got {label!r}"
    )


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _initial_status(cfg: dict, run_dir: Path) -> dict:
    experiment = cfg["experiment"]
    training = cfg.get("training", {})
    candidate = {
        "experiment": experiment["name"],
        "kind": experiment["kind"],
        "dataset": cfg["dataset"]["name"],
    }
    if experiment["kind"] == "qka":
        candidate.update(
            optimizer=training["optimizer"],
            ansatz=cfg["kernel"]["ansatz"],
            subkernel_size=training["subkernel_size"],
            num_subkernels=training["num_subkernels"],
            sampler=training["sampler"],
            switching=training["switching"],
        )
    # A sweep coordinator passes its own candidate description so that
    # run_status.json and sweep_status.json agree exactly.
    if "sweep_candidate" in cfg:
        candidate = cfg["sweep_candidate"]
    return {
        "schema_version": 1,
        "run_id": f"{run_dir.name}-{uuid.uuid4().hex[:8]}",
        "sweep_id": cfg.get("sweep_id"),
        "candidate": candidate,
        "seed": int(cfg["seed"]),
        "repetition": int(cfg["seed"]),
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(_REPO_ROOT),
        "dataset": {
            "name": cfg["dataset"]["name"],
            "splits": {},
            "preprocessing": "",
            "subset": "",
        },
        "selection": {
            "name": "lowest_recorded_training_loss"
            if experiment["kind"] == "qka"
            else "validation_roc_auc",
            "direction": "minimize" if experiment["kind"] == "qka" else "maximize",
            "split": "train" if experiment["kind"] == "qka" else "validation",
            "checkpoint": None,
        },
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "config_sha256": sha256(run_dir / "config_snapshot.json"),
        "metrics_path": "metrics.json",
        "metrics_sha256": None,
        "error": None,
    }


def _evaluate(
    kernel,
    prepared_train,
    prepared_test,
    splits,
    theta,
    svc_c_setting,
    evaluation_cfg,
    seed,
):
    train_kernel_matrix = kernel.matrix(prepared_train, theta)
    test_kernel_matrix = kernel.matrix(prepared_test, theta, prepared_train)
    selection = None
    if svc_c_setting == "select":
        svc_c, scores = select_svc_c(
            train_kernel_matrix,
            splits.train_labels,
            [float(value) for value in evaluation_cfg["c_grid"]],
            float(evaluation_cfg["validation_fraction"]),
            seed,
        )
        selection = {"selected_c": svc_c, "validation_roc_auc": scores}
    else:
        svc_c = float(svc_c_setting)
    metrics = kernel_svc_metrics(
        train_kernel_matrix,
        splits.train_labels,
        test_kernel_matrix,
        splits.test_labels,
        svc_c,
        seed,
    )
    if selection is not None:
        metrics["c_selection"] = selection
    return metrics


def _log_evaluation(label: str, metrics: dict) -> None:
    logger.info(
        "EVALUATION_COMPLETED | split=test | kernel=%s | roc_auc=%.4f | roc_auc_decision=%.4f "
        "| f1_weighted=%.4f | accuracy=%.4f | C=%g",
        label,
        metrics["roc_auc"],
        metrics["roc_auc_decision"],
        metrics["f1_weighted"],
        metrics["accuracy"],
        metrics["svc_c"],
    )


def _build_kernels(kernel_cfg: dict, dtype) -> tuple[Any, Any, dict]:
    """Build the trainable kernel, its feature-map-only control and metadata.

    ``kernel.backend = "statevector"`` is the paper's gate-based kernel
    (``lib/circuits.py``); ``"merlin"`` is the Phase 4 photonic adaptation
    (``lib/kernel_merlin.py``), whose only ansatz is the trainable MZI mesh
    ``"mesh"``. Both kernels expose ``prepare``, ``matrix`` and
    ``num_parameters``, and share prepared features with their control.

    Raises
    ------
    ValueError
        If the backend is unknown or the ansatz does not belong to it.
    """
    backend = kernel_cfg["backend"]
    ansatz = kernel_cfg["ansatz"]
    if backend == "statevector":
        num_qubits = int(kernel_cfg["num_qubits"])
        feature_map = build_feature_map(
            kernel_cfg["feature_map"], num_qubits, kernel_cfg["feature_map_options"]
        )
        kernel = FidelityKernel(
            feature_map,
            build_ansatz(ansatz, num_qubits, int(kernel_cfg["ansatz_reps"])),
            dtype,
        )
        control = FidelityKernel(
            feature_map, build_ansatz("none", num_qubits, 0), dtype
        )
        metadata = {
            "backend": backend,
            "feature_map": kernel_cfg["feature_map"],
            "feature_map_options": kernel_cfg["feature_map_options"],
            "num_qubits": num_qubits,
            "ansatz": ansatz,
            "ansatz_reps": int(kernel_cfg["ansatz_reps"]),
            "num_parameters": kernel.num_parameters,
        }
        return kernel, control, metadata
    if backend == "merlin":
        if ansatz != "mesh":
            raise ValueError(
                f"merlin backend supports only ansatz 'mesh', got {ansatz!r}"
            )
        kernel = build_merlin_kernel(kernel_cfg, trainable_mesh=True, dtype=dtype)
        control = build_merlin_kernel(kernel_cfg, trainable_mesh=False, dtype=dtype)
        metadata = {
            "ansatz": ansatz,
            "num_parameters": kernel.num_parameters,
            **kernel.hardware_description(),
        }
        return kernel, control, metadata
    raise ValueError(
        f"Unknown kernel backend {backend!r}; expected statevector or merlin"
    )


def _run_qka(cfg: dict, run_dir: Path, splits, status: dict) -> dict:
    seed = int(cfg["seed"])
    kernel_cfg, training_cfg, evaluation_cfg = (
        cfg["kernel"],
        cfg["training"],
        cfg["evaluation"],
    )
    dtype = _complex_dtype(cfg)
    kernel, feature_map_only_kernel, kernel_metadata = _build_kernels(kernel_cfg, dtype)
    prepared_train = kernel.prepare(splits.train_features)
    prepared_test = kernel.prepare(splits.test_features)

    num_train = splits.train_labels.size
    subkernel_size = training_cfg["subkernel_size"]
    subkernel_size = num_train if subkernel_size == "full" else int(subkernel_size)
    num_subkernels = int(training_cfg["num_subkernels"])
    is_full_kernel = subkernel_size == num_train

    # theta_init = init_scale * U(-pi, pi) (authors' code), from a seed stream
    # that does not depend on k or s, so all cells of a seed share theta_init.
    theta_init = float(kernel_cfg["init_scale"]) * np.random.default_rng(
        [seed, THETA_INIT_STREAM]
    ).uniform(-np.pi, np.pi, kernel.num_parameters)
    optimizer_options = training_cfg["optimizer_options"]
    logger.info(
        "TRAINING_STARTED | optimizer=%s | ansatz=%s | parameters=%d | k=%d | s=%d | m=%d "
        "| sampler=%s | switching=%s | maxiter=%s",
        training_cfg["optimizer"],
        kernel_cfg["ansatz"],
        kernel.num_parameters,
        subkernel_size,
        num_subkernels,
        num_train,
        training_cfg["sampler"],
        training_cfg["switching"],
        optimizer_options["maxiter"],
    )
    result = train_kernel(
        kernel,
        prepared_train,
        splits.train_labels,
        theta_init,
        subkernel_size=subkernel_size,
        num_subkernels=num_subkernels,
        sampler_name=training_cfg["sampler"],
        switching=training_cfg["switching"],
        svc_c=float(training_cfg["loss_svc_c"]),
        optimizer_name=training_cfg["optimizer"],
        optimizer_options=optimizer_options,
        sampler_rng=np.random.default_rng([seed, SAMPLER_STREAM]),
        optimizer_rng=np.random.default_rng([seed, OPTIMIZER_STREAM]),
    )
    stop = result.stop_record
    logger.info(
        "TRAINING_COMPLETED | iterations=%d | stop_iteration=%d | stop_loss=%.6f | evaluations=%d "
        "| queries_offdiag_to_stop=%d | queries_offdiag_total=%d | wall_time_s=%.2f",
        len(result.iterations),
        stop["iteration"],
        stop["loss"],
        result.total_evaluations,
        stop["cumulative_queries_offdiag"],
        result.total_queries_offdiag,
        result.wall_time_seconds,
    )
    status["selection"]["checkpoint"] = f"iteration {stop['iteration']}"

    _write_iterations(run_dir / "iterations.csv", result.iterations)
    np.savez_compressed(
        run_dir / "trajectory.npz",
        theta_init=result.theta_init,
        thetas=np.array(result.thetas),
        theta_final=result.theta_final,
        stop_index=result.stop_index,
    )
    logger.info("ARTIFACT_WRITTEN | path=iterations.csv | path=trajectory.npz")

    svc_c_setting = evaluation_cfg["svc_c"]
    evaluations = {}
    logger.info("EVALUATION_STARTED | split=test | kernel=trained_at_stop")
    evaluations["trained_at_stop"] = _evaluate(
        kernel,
        prepared_train,
        prepared_test,
        splits,
        result.theta_stop,
        svc_c_setting,
        evaluation_cfg,
        seed,
    )
    _log_evaluation("trained_at_stop", evaluations["trained_at_stop"])
    controls = evaluation_cfg["controls"]
    for control in controls:
        logger.info("EVALUATION_STARTED | split=test | kernel=%s", control)
        if control == "untrained":
            metrics = _evaluate(
                kernel,
                prepared_train,
                prepared_test,
                splits,
                theta_init,
                svc_c_setting,
                evaluation_cfg,
                seed,
            )
        elif control == "final_iterate":
            metrics = _evaluate(
                kernel,
                prepared_train,
                prepared_test,
                splits,
                result.theta_final,
                svc_c_setting,
                evaluation_cfg,
                seed,
            )
        elif control == "feature_map_only":
            metrics = _evaluate(
                feature_map_only_kernel,
                prepared_train,
                prepared_test,
                splits,
                np.zeros(0),
                svc_c_setting,
                evaluation_cfg,
                seed,
            )
        else:
            raise ValueError(f"Unknown evaluation control {control!r}")
        evaluations[control] = metrics
        _log_evaluation(control, metrics)

    every = int(evaluation_cfg["trajectory_eval_every"])
    if every > 0:
        _evaluate_trajectory(
            run_dir,
            kernel,
            prepared_train,
            prepared_test,
            splits,
            result,
            every,
            svc_c_setting,
            evaluation_cfg,
            seed,
        )

    full_queries_per_eval = queries_symmetric(num_train)
    return {
        "experiment": cfg["experiment"],
        "seed": seed,
        "dataset": splits.info,
        "kernel": kernel_metadata,
        "training": {
            "optimizer": training_cfg["optimizer"],
            "optimizer_options": optimizer_options,
            "subkernel_size": subkernel_size,
            "num_subkernels": num_subkernels,
            "is_full_kernel": is_full_kernel,
            "num_train": int(num_train),
            "sampler": training_cfg["sampler"],
            "switching": training_cfg["switching"],
            "loss_svc_c": float(training_cfg["loss_svc_c"]),
            "iterations_run": len(result.iterations),
            "stop_iteration": stop["iteration"],
            "stop_loss": stop["loss"],
            "evaluations_to_stop": stop["cumulative_evaluations"],
            "evaluations_total": result.total_evaluations,
            "queries_offdiag_to_stop": stop["cumulative_queries_offdiag"],
            "queries_square_to_stop": stop["cumulative_queries_square"],
            "queries_offdiag_total": result.total_queries_offdiag,
            "queries_square_total": result.total_queries_square,
            "queries_offdiag_per_full_kernel_evaluation": full_queries_per_eval,
            "final_kernel_queries": {
                "train_offdiag": full_queries_per_eval,
                "test": int(splits.train_labels.size * splits.test_labels.size),
            },
            "wall_time_seconds": result.wall_time_seconds,
        },
        "evaluation": evaluations,
    }


def _write_iterations(path: Path, iterations: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(iterations[0].keys()))
        writer.writeheader()
        writer.writerows(iterations)


def _evaluate_trajectory(
    run_dir,
    kernel,
    prepared_train,
    prepared_test,
    splits,
    result,
    every,
    svc_c_setting,
    evaluation_cfg,
    seed,
):
    """Test metrics at every ``every``-th recorded iterate (offline analysis only).

    These evaluations are not training queries; they support the
    query-matched (B3) and queries-to-target analyses of the Fair Baseline Plan.
    """
    indices = sorted(
        set(range(every - 1, len(result.thetas), every)) | {len(result.thetas) - 1}
    )
    rows = []
    for index in indices:
        metrics = _evaluate(
            kernel,
            prepared_train,
            prepared_test,
            splits,
            result.thetas[index],
            svc_c_setting,
            evaluation_cfg,
            seed,
        )
        record = result.iterations[index]
        rows.append(
            {
                "iteration": record["iteration"],
                "loss": record["loss"],
                "cumulative_queries_offdiag": record["cumulative_queries_offdiag"],
                "roc_auc": metrics["roc_auc"],
                "roc_auc_decision": metrics["roc_auc_decision"],
                "f1_weighted": metrics["f1_weighted"],
                "accuracy": metrics["accuracy"],
            }
        )
        logger.info(
            "EVALUATION_COMPLETED | split=test | kernel=checkpoint | iteration=%d | roc_auc=%.4f | f1_weighted=%.4f",
            record["iteration"],
            metrics["roc_auc"],
            metrics["f1_weighted"],
        )
    _write_iterations(run_dir / "trajectory_eval.csv", rows)
    logger.info(
        "ARTIFACT_WRITTEN | path=trajectory_eval.csv | checkpoints=%d", len(rows)
    )


def _run_classical_grid(cfg: dict, splits) -> dict:
    grid_cfg = cfg["classical_grid"]
    logger.info("EVALUATION_STARTED | split=validation | kernel=classical_grid")
    result = classical_kernel_grid(
        splits.train_features,
        splits.train_labels,
        splits.test_features,
        splits.test_labels,
        grid_cfg,
        float(grid_cfg["validation_fraction"]),
        int(cfg["seed"]),
    )
    test = result["test"]
    logger.info(
        "EVALUATION_COMPLETED | split=test | kernel=classical_grid | selected=%s | roc_auc=%.4f "
        "| roc_auc_decision=%.4f | f1_weighted=%.4f | accuracy=%.4f",
        json.dumps(result["selected"]),
        test["roc_auc"],
        test["roc_auc_decision"],
        test["f1_weighted"],
        test["accuracy"],
    )
    return {
        "experiment": cfg["experiment"],
        "seed": int(cfg["seed"]),
        "dataset": splits.info,
        "classical_grid": result,
    }


def train_and_evaluate(cfg: dict, run_dir: Path) -> dict:
    """Run one configured QKA_subsampling experiment end to end.

    Parameters
    ----------
    cfg : dict
        Resolved configuration (defaults + config file + CLI overrides).
    run_dir : pathlib.Path
        Timestamped output directory created by the shared runtime.

    Returns
    -------
    dict
        The metrics written to ``metrics.json``.

    Raises
    ------
    KeyError
        If a required configuration key is missing.
    ValueError
        If a configuration value is invalid.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config_snapshot.json"
    if not config_path.exists():
        config_path.write_text(
            json.dumps(cfg, indent=2, default=_json_default), encoding="utf-8"
        )
    status_path = run_dir / "run_status.json"
    status = _initial_status(cfg, run_dir)
    write_json(status_path, status)
    logger.info(
        "RUN_STARTED | run_id=%s | experiment=%s | kind=%s | seed=%s | device=%s",
        status["run_id"],
        cfg["experiment"]["name"],
        cfg["experiment"]["kind"],
        cfg["seed"],
        cfg["device"],
    )
    try:
        started = time.perf_counter()
        splits = load_dataset(cfg, int(cfg["seed"]))
        status["dataset"] = {
            key: splits.info[key]
            for key in ("name", "splits", "preprocessing", "subset")
        }
        write_json(status_path, status)
        logger.info(
            "DATASET_READY | name=%s | splits=%s | preprocessing=%s | subset=%s",
            splits.info["name"],
            json.dumps(splits.info["splits"]),
            splits.info["preprocessing"],
            splits.info["subset"],
        )
        kind = cfg["experiment"]["kind"]
        if kind == "qka":
            metrics = _run_qka(cfg, run_dir, splits, status)
        elif kind == "classical_grid":
            metrics = _run_classical_grid(cfg, splits)
        else:
            raise ValueError(
                f"Unknown experiment kind {kind!r}; expected qka or classical_grid"
            )
        metrics["run_wall_time_seconds"] = time.perf_counter() - started
        metrics_path = run_dir / "metrics.json"
        write_json(metrics_path, json.loads(json.dumps(metrics, default=_json_default)))
        logger.info("METRICS_WRITTEN | path=metrics.json")
        status.update(
            status="COMPLETED",
            completed_at=utc_now(),
            metrics_sha256=sha256(metrics_path),
        )
        write_json(status_path, status)
        logger.info(
            "RUN_COMPLETED | run_id=%s | wall_time_s=%.2f",
            status["run_id"],
            metrics["run_wall_time_seconds"],
        )
        return metrics
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(status_path, status)
        logger.exception("RUN_FAILED | run_id=%s", status["run_id"])
        raise
