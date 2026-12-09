"""Launch a grid of QKA runs through the shared runtime and track it as a sweep.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/run_sweep.py \
        papers/QKA_subsampling/configs/sweeps/e4_coset_spsa.json

A sweep spec (``configs/sweeps/*.json``) names a base config, the seeds, the
ansatze and the ``[k, s]`` cells (``"full"`` means ``k = m``), plus optional
extra overrides per sweep. Every cell x seed becomes one run of
``implementation.py --paper QKA_subsampling`` with its own candidate config and
its own output folder, so parallel runs never share a log file.

Writes ``<sweep_dir>/sweep.log``, ``sweep_status.json`` (experiment-logging
contract) and ``summary.csv`` built from each run's ``metrics.json``.
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parents[1]
sys.path.insert(0, str(PAPER_DIR))

from lib.experiment_logging import (  # noqa: E402
    configure_logging,
    git_state,
    sweep_progress,
    utc_now,
    write_json,
)

logger = logging.getLogger("run_sweep")


def deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def expand_candidates(spec: dict) -> list[dict]:
    """Return one candidate (overrides + identity) per ansatz x cell x seed.

    A spec without ``cells`` (classical-kernel baselines) expands to one
    candidate per seed; it must then not name ``ansatze`` either.
    """
    base = json.loads((PAPER_DIR / spec["base_config"]).read_text())
    candidates = []
    if "cells" not in spec:
        if "ansatze" in spec:
            raise ValueError("a spec with 'ansatze' must also define 'cells'")
        for seed in spec["seeds"]:
            overrides = deep_merge(spec.get("overrides", {}), {"seed": seed})
            candidates.append(
                {
                    "run_label": f"seed{seed}",
                    "seed": seed,
                    "candidate": {"experiment": base["experiment"]["name"]},
                    "config": deep_merge(base, overrides),
                }
            )
        return candidates
    for ansatz in spec["ansatze"]:
        for cell in spec["cells"]:
            subkernel_size, num_subkernels = cell[0], int(cell[1])
            extra = cell[2] if len(cell) > 2 else {}
            for seed in spec["seeds"]:
                label = f"{ansatz}_k{subkernel_size}_s{num_subkernels}"
                if extra:
                    label += "_" + "_".join(
                        f"{key.split('.')[-1]}{value}"
                        for key, value in sorted(_flatten(extra).items())
                    )
                label += f"_seed{seed}"
                overrides = deep_merge(
                    spec.get("overrides", {}),
                    {
                        "seed": seed,
                        "kernel": {"ansatz": ansatz},
                        "training": {
                            "subkernel_size": subkernel_size,
                            "num_subkernels": num_subkernels,
                        },
                    },
                )
                overrides = deep_merge(overrides, extra)
                candidates.append(
                    {
                        "run_label": label,
                        "seed": seed,
                        "candidate": {
                            "ansatz": ansatz,
                            "subkernel_size": subkernel_size,
                            "num_subkernels": num_subkernels,
                            **_flatten(extra),
                        },
                        "config": deep_merge(base, overrides),
                    }
                )
    return candidates


def _flatten(tree: dict, prefix: str = "") -> dict:
    flat = {}
    for key, value in tree.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(_flatten(value, path))
        else:
            flat[path] = value
    return flat


SUMMARY_FIELDS = [
    "run_label",
    "status",
    "seed",
    "ansatz",
    "optimizer",
    "subkernel_size",
    "num_subkernels",
    "num_train",
    "iterations_run",
    "stop_iteration",
    "queries_offdiag_to_stop",
    "queries_square_to_stop",
    "queries_offdiag_total",
    "roc_auc",
    "roc_auc_decision",
    "f1_weighted",
    "accuracy",
    "untrained_roc_auc",
    "untrained_f1_weighted",
    "final_roc_auc",
    "final_f1_weighted",
    "feature_map_only_roc_auc",
    "feature_map_only_f1_weighted",
    "selected_kernel",
    "selected_c",
    "selected_gamma",
    "validation_roc_auc",
    "run_dir",
]

# Source files whose content defines a run's behaviour. The paper folder may be
# uncommitted during a reproduction, so the git SHA alone does not pin it.
FINGERPRINT_GLOBS = ("lib/*.py", "utils/run_sweep.py", "cli.json", "configs/*.json")
PROGRESS_INTERVAL_SECONDS = 15.0


def code_fingerprint() -> dict:
    """SHA-256 over the paper's source and config files, sorted by path."""
    digest = hashlib.sha256()
    files = sorted(
        path for pattern in FINGERPRINT_GLOBS for path in PAPER_DIR.glob(pattern)
    )
    for path in files:
        digest.update(str(path.relative_to(PAPER_DIR)).encode())
        digest.update(path.read_bytes())
    return {"paper_code_sha256": digest.hexdigest(), "paper_code_files": len(files)}


def update_progress(entry: dict, sweep_dir: Path, maxiter: int | None) -> bool:
    """Set ``entry["progress"]`` from the run log's completed-iteration count.

    Returns True when the value changed. Classical runs have no iteration
    denominator and are skipped.
    """
    if maxiter is None:
        return False
    logs = sorted((sweep_dir / "runs" / entry["run_label"]).glob("run_*/run.log"))
    if len(logs) != 1:
        return False
    current = logs[0].read_text(errors="replace").count("TRAIN_ITERATION_COMPLETED")
    progress = {"current": current, "total": maxiter, "unit": "iteration"}
    if entry.get("progress") == progress:
        return False
    entry["progress"] = progress
    return True


def summary_row(entry: dict, sweep_dir: Path) -> dict:
    row = {
        "run_label": entry["run_label"],
        "status": entry["status"],
        "seed": entry["seed"],
        "run_dir": entry["run_dir"],
    }
    if entry["status"] != "COMPLETED":
        return row
    metrics = json.loads((sweep_dir / entry["metrics_path"]).read_text())
    if "classical_grid" in metrics:
        grid = metrics["classical_grid"]
        row.update(
            num_train=metrics["dataset"]["splits"]["train"],
            selected_kernel=grid["selected"]["kernel"],
            selected_c=grid["selected"]["C"],
            selected_gamma=grid["selected"]["gamma"],
            validation_roc_auc=grid["selected"]["validation_roc_auc"],
            **{
                key: grid["test"][key]
                for key in ("roc_auc", "roc_auc_decision", "f1_weighted", "accuracy")
            },
        )
        return row
    training, evaluation = metrics["training"], metrics["evaluation"]
    row.update(
        ansatz=metrics["kernel"]["ansatz"],
        optimizer=training["optimizer"],
        subkernel_size=training["subkernel_size"],
        num_subkernels=training["num_subkernels"],
        num_train=training["num_train"],
        iterations_run=training["iterations_run"],
        stop_iteration=training["stop_iteration"],
        queries_offdiag_to_stop=training["queries_offdiag_to_stop"],
        queries_square_to_stop=training["queries_square_to_stop"],
        queries_offdiag_total=training["queries_offdiag_total"],
        **{
            key: evaluation["trained_at_stop"][key]
            for key in ("roc_auc", "roc_auc_decision", "f1_weighted", "accuracy")
        },
    )
    for control, prefix in (
        ("untrained", "untrained"),
        ("final_iterate", "final"),
        ("feature_map_only", "feature_map_only"),
    ):
        if control in evaluation:
            row[f"{prefix}_roc_auc"] = evaluation[control]["roc_auc"]
            row[f"{prefix}_f1_weighted"] = evaluation[control]["f1_weighted"]
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a QKA_subsampling sweep")
    parser.add_argument(
        "spec", type=Path, help="Sweep spec JSON (configs/sweeps/*.json)"
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=PAPER_DIR / "outdir",
        help="Parent folder of the sweep directory",
    )
    parser.add_argument(
        "--max-parallel",
        type=int,
        default=None,
        help="Override the spec's max_parallel",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only write candidate configs and the planned status",
    )
    args = parser.parse_args()

    spec = json.loads(args.spec.read_text())
    sweep_id = f"{spec['name']}_{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    sweep_dir = (args.outdir / f"sweep_{sweep_id}").resolve()
    sweep_dir.mkdir(parents=True)
    configure_logging(sweep_dir / "sweep.log")
    max_parallel = args.max_parallel or int(spec["max_parallel"])
    threads = str(spec["threads_per_run"])

    candidates = expand_candidates(spec)
    status = {
        "schema_version": 1,
        "sweep_id": sweep_id,
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": {**git_state(REPO_ROOT), **code_fingerprint()},
        "expected_runs": len(candidates),
        "runs": [],
        "summary_path": None,
        "selected_candidates": [],
        "error": None,
        "spec": spec,
    }
    for candidate in candidates:
        candidate["config"]["sweep_id"] = sweep_id
        candidate["config"]["sweep_candidate"] = candidate["candidate"]
        config_path = sweep_dir / "configs" / f"{candidate['run_label']}.json"
        write_json(config_path, candidate["config"])
        status["runs"].append(
            {
                "run_id": None,
                "run_label": candidate["run_label"],
                "candidate": candidate["candidate"],
                "seed": candidate["seed"],
                "repetition": candidate["seed"],
                "status": "PLANNED",
                "run_dir": None,
                "run_log": None,
                "run_status": None,
                "config_path": str(config_path.relative_to(sweep_dir)),
                "metrics_path": None,
            }
        )
    write_json(sweep_dir / "sweep_status.json", status)
    logger.info(
        "SWEEP_STARTED | sweep_id=%s | expected_runs=%d | max_parallel=%d | spec=%s",
        sweep_id,
        len(candidates),
        max_parallel,
        args.spec,
    )
    if args.dry_run:
        status.update(
            status="PARTIAL",
            completed_at=utc_now(),
            error={"type": "DryRun", "message": "dry run: no candidate launched"},
        )
        write_json(sweep_dir / "sweep_status.json", status)
        logger.info("SWEEP_PARTIAL | dry run | configs=%s", sweep_dir / "configs")
        return 0

    env = dict(
        os.environ,
        OMP_NUM_THREADS=threads,
        OPENBLAS_NUM_THREADS=threads,
        MKL_NUM_THREADS=threads,
        VECLIB_MAXIMUM_THREADS=threads,
    )
    pending = list(range(len(candidates)))
    running: dict[int, subprocess.Popen] = {}
    maxiter_by_index = [
        (
            int(candidate["config"]["training"]["optimizer_options"]["maxiter"])
            if candidate["config"]["experiment"]["kind"] == "qka"
            else None
        )
        for candidate in candidates
    ]
    last_progress_check = time.monotonic()
    try:
        while pending or running:
            while pending and len(running) < max_parallel:
                index = pending.pop(0)
                entry = status["runs"][index]
                run_parent = sweep_dir / "runs" / entry["run_label"]
                run_parent.mkdir(parents=True)
                command = [
                    sys.executable,
                    str(REPO_ROOT / "implementation.py"),
                    "--paper",
                    "QKA_subsampling",
                    "--config",
                    str(sweep_dir / entry["config_path"]),
                    "--outdir",
                    str(run_parent),
                ]
                stdout = (run_parent / "stdout.txt").open("w")
                running[index] = subprocess.Popen(
                    command,
                    cwd=REPO_ROOT,
                    env=env,
                    stdout=stdout,
                    stderr=subprocess.STDOUT,
                )
                entry["status"] = "RUNNING"
                write_json(sweep_dir / "sweep_status.json", status)
                logger.info(
                    "CANDIDATE_STARTED | run_label=%s | candidate=%s",
                    entry["run_label"],
                    json.dumps(entry["candidate"]),
                )
                logger.info("SWEEP_PROGRESS | %s", sweep_progress(status))
            time.sleep(1.0)
            if time.monotonic() - last_progress_check >= PROGRESS_INTERVAL_SECONDS:
                last_progress_check = time.monotonic()
                changed = [
                    update_progress(
                        status["runs"][index], sweep_dir, maxiter_by_index[index]
                    )
                    for index in running
                ]
                if any(changed):
                    write_json(sweep_dir / "sweep_status.json", status)
                    logger.info("SWEEP_PROGRESS | %s", sweep_progress(status))
            for index, process in list(running.items()):
                if process.poll() is None:
                    continue
                del running[index]
                entry = status["runs"][index]
                run_dirs = sorted(
                    (sweep_dir / "runs" / entry["run_label"]).glob("run_*")
                )
                if len(run_dirs) != 1:
                    entry["status"] = "FAILED"
                    logger.error(
                        "CANDIDATE_FAILED | run_label=%s | reason=found %d run directories",
                        entry["run_label"],
                        len(run_dirs),
                    )
                else:
                    run_dir = run_dirs[0]
                    run_status = (
                        json.loads((run_dir / "run_status.json").read_text())
                        if (run_dir / "run_status.json").exists()
                        else {}
                    )
                    relative = run_dir.relative_to(sweep_dir)
                    entry.update(
                        run_id=run_status.get("run_id"),
                        run_dir=str(relative),
                        run_log=str(relative / "run.log"),
                        run_status=str(relative / "run_status.json"),
                        config_path=str(relative / "config_snapshot.json"),
                        metrics_path=str(relative / "metrics.json"),
                    )
                    if (
                        process.returncode == 0
                        and run_status.get("status") == "COMPLETED"
                    ):
                        entry["status"] = "COMPLETED"
                        logger.info(
                            "CANDIDATE_COMPLETED | run_label=%s | metrics=%s",
                            entry["run_label"],
                            entry["metrics_path"],
                        )
                    else:
                        entry["status"] = "FAILED"
                        logger.error(
                            "CANDIDATE_FAILED | run_label=%s | returncode=%s | error=%s",
                            entry["run_label"],
                            process.returncode,
                            run_status.get("error"),
                        )
                write_json(sweep_dir / "sweep_status.json", status)
                logger.info("SWEEP_PROGRESS | %s", sweep_progress(status))
    except Exception as exc:
        for process in running.values():
            process.terminate()
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(sweep_dir / "sweep_status.json", status)
        logger.exception("SWEEP_FAILED | sweep_id=%s", sweep_id)
        raise

    rows = [summary_row(entry, sweep_dir) for entry in status["runs"]]
    with (sweep_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=SUMMARY_FIELDS, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)
    failed = [
        entry["run_label"] for entry in status["runs"] if entry["status"] != "COMPLETED"
    ]
    status.update(
        status="PARTIAL" if failed else "COMPLETED",
        completed_at=utc_now(),
        summary_path="summary.csv",
    )
    if failed:
        status["error"] = {
            "type": "CandidateFailures",
            "message": f"{len(failed)} runs failed: {failed}",
        }
    write_json(sweep_dir / "sweep_status.json", status)
    if failed:
        logger.info(
            "SWEEP_PARTIAL | sweep_id=%s | summary=summary.csv | failed=%d",
            sweep_id,
            len(failed),
        )
        return 1
    logger.info(
        "SWEEP_COMPLETED | summary=summary.csv | selected=none (grid evaluation, no selection)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
