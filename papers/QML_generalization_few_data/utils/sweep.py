"""Seed-repetition sweep coordinator over one or more candidates.

Launches one ``implementation.py`` run per (candidate, seed) as a separate
process with ``--num-threads 1``, at most ``--max-parallel`` at a time. Each
worker writes its own run directory under
``<sweep_dir>/<candidate label>/seed<k>/``; only this coordinator writes
``sweep.log`` and ``sweep_status.json``. After all workers end, the summary
is computed from the workers' ``metrics.json`` files (``summary.json``,
``summary.csv``).

Without ``--select-metric`` the sweep only aggregates repetitions (for
example a training-set-size grid) and ``selected_candidates`` is empty. With
it, candidates are ranked on the mean of that final metric under the
predeclared direction and tie tolerance; a partial sweep selects nothing.

Usage (from the repository root)::

    .venv/bin/python papers/QML_generalization_few_data/utils/sweep.py --name e1s \\
        --seeds 0 1 2 3 4 --max-parallel 4 \\
        --variant N5 configs/qcnn_e1s_original.json "--n-train 5" \\
        --variant N10 configs/qcnn_e1s_original.json "--n-train 10"
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import shlex
import subprocess
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
sys.path[:0] = [str(REPO_ROOT), str(PROJECT_DIR)]

from lib.experiment_logging import git_state, sweep_progress, utc_now, write_json  # noqa: E402
from lib.summary import aggregate_runs, load_metrics, select_candidates  # noqa: E402

logger = logging.getLogger("sweep")
POLL_SECONDS = 20
# The repository sits in a synced Desktop folder where a read can fail with a
# transient ``TimeoutError`` (Errno 60); one such read killed the first P2b
# coordinator. Retry a few times, then let the error propagate.
READ_ATTEMPTS = 4
READ_RETRY_SECONDS = 5


def read_json(path: Path) -> dict:
    """``json.loads(path.read_text())``, retrying transient ``OSError`` reads."""
    for attempt in range(1, READ_ATTEMPTS + 1):
        try:
            return json.loads(path.read_text())
        except OSError as error:
            if attempt == READ_ATTEMPTS:
                raise
            logger.warning(
                "READ_RETRY | path=%s | attempt=%d | error=%r", path, attempt, error
            )
            time.sleep(READ_RETRY_SECONDS)
    raise AssertionError("unreachable")


def configure_sweep_logging(log_path: Path) -> None:
    """Coordinator-only file and console logging, in UTC."""
    handlers = [
        logging.FileHandler(log_path, encoding="utf-8"),
        logging.StreamHandler(sys.stderr),
    ]
    logging.Formatter.converter = time.gmtime
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        handlers=handlers,
        force=True,
    )


def find_run_dir(seed_dir: Path) -> Path | None:
    """The single ``run_*`` directory a worker created, if it exists yet."""
    candidates = sorted(seed_dir.glob("run_*"))
    if len(candidates) > 1:
        raise RuntimeError(
            f"Expected one run directory in {seed_dir}, found {len(candidates)}"
        )
    return candidates[0] if candidates else None


def refresh_entry(entry: dict, sweep_dir: Path) -> None:
    """Fill the run paths and progress of one sweep entry from its worker's files."""
    run_dir = find_run_dir(sweep_dir / entry["_seed_dir"])
    if run_dir is None:
        return
    relative = run_dir.relative_to(sweep_dir).as_posix()
    entry.update(
        run_id=run_dir.name,
        run_dir=relative,
        run_log=f"{relative}/run.log",
        run_status=f"{relative}/run_status.json",
        config_path=f"{relative}/config_snapshot.json",
        metrics_path=f"{relative}/metrics.json",
    )
    status_file = run_dir / "run_status.json"
    if status_file.is_file():
        progress = read_json(status_file).get("progress")
        if progress:
            entry["progress"] = progress


def public(status: dict) -> dict:
    """Sweep status without coordinator-private keys."""
    return {
        **status,
        "runs": [
            {key: value for key, value in run.items() if not key.startswith("_")}
            for run in status["runs"]
        ],
    }


def parse_variants(args: argparse.Namespace) -> list[dict]:
    """Variants as ``{label, config, extra}``; without ``--variant``, one from ``--config`` and the trailing flags."""
    if args.variant:
        return [
            {"label": label, "config": config, "extra": shlex.split(extra)}
            for label, config, extra in args.variant
        ]
    if not args.config:
        raise SystemExit(
            "Give --config (with optional trailing flags) or at least one --variant"
        )
    return [
        {
            "label": "main",
            "config": args.config,
            "extra": [arg for arg in args.run_args if arg != "--"],
        }
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--config", help="Experiment config, relative to the paper folder"
    )
    parser.add_argument(
        "--variant",
        nargs=3,
        action="append",
        metavar=("LABEL", "CONFIG", "EXTRA_ARGS"),
        help="One planned variant: label, config and a quoted string of extra run flags. Repeatable.",
    )
    parser.add_argument(
        "--name", required=True, help="Short sweep name, used in the sweep ID"
    )
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--max-parallel", type=int, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--select-metric",
        default=None,
        help="Final metric to select a candidate on (for example validation_loss)",
    )
    parser.add_argument("--direction", choices=("min", "max"), default=None)
    parser.add_argument("--tie-tolerance", type=float, default=None)
    parser.add_argument(
        "run_args",
        nargs=argparse.REMAINDER,
        help="Extra run flags after '--' (single-variant form)",
    )
    args = parser.parse_args(argv)
    variants = parse_variants(args)
    if args.select_metric and (args.direction is None or args.tie_tolerance is None):
        raise SystemExit("--select-metric needs --direction and --tie-tolerance")

    sweep_id = f"{args.name}_{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    sweep_dir = PROJECT_DIR / "outdir" / "sweeps" / sweep_id
    sweep_dir.mkdir(parents=True)
    configure_sweep_logging(sweep_dir / "sweep.log")
    runs = []
    for variant in variants:
        candidate = " ".join([variant["config"], *variant["extra"]])
        for repetition, seed in enumerate(args.seeds):
            runs.append(
                {
                    "run_id": None,
                    "candidate": candidate,
                    "seed": seed,
                    "repetition": repetition,
                    "status": "PLANNED",
                    "run_dir": None,
                    "run_log": None,
                    "run_status": None,
                    "config_path": None,
                    "metrics_path": None,
                    "_variant": variant,
                    "_seed_dir": f"{variant['label']}/seed{seed}",
                }
            )
    status = {
        "schema_version": 1,
        "sweep_id": sweep_id,
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(REPO_ROOT),
        "expected_runs": len(runs),
        "runs": runs,
        "summary_path": None,
        "selected_candidates": [],
        "error": None,
    }
    write_json(sweep_dir / "sweep_status.json", public(status))
    logger.info(
        "SWEEP_STARTED | sweep_id=%s | expected_runs=%d | variants=%s | seeds=%s",
        sweep_id,
        len(runs),
        ",".join(variant["label"] for variant in variants),
        args.seeds,
    )
    try:
        pending = list(runs)
        running: dict[int, tuple[subprocess.Popen, dict]] = {}
        while pending or running:
            while pending and len(running) < args.max_parallel:
                entry = pending.pop(0)
                variant = entry["_variant"]
                seed_dir = sweep_dir / entry["_seed_dir"]
                seed_dir.mkdir(parents=True)
                command = [
                    args.python,
                    "implementation.py",
                    "--paper",
                    "QML_generalization_few_data",
                    "--config",
                    variant["config"],
                    "--seed",
                    str(entry["seed"]),
                    "--outdir",
                    str(seed_dir),
                    "--num-threads",
                    "1",
                    "--sweep-id",
                    sweep_id,
                    "--candidate",
                    entry["candidate"],
                    "--repetition",
                    str(entry["repetition"]),
                    *variant["extra"],
                ]
                console = (seed_dir / "console.log").open("w", encoding="utf-8")
                process = subprocess.Popen(
                    command, cwd=REPO_ROOT, stdout=console, stderr=subprocess.STDOUT
                )
                entry.update(status="RUNNING", command=shlex.join(command))
                running[process.pid] = (process, entry)
                logger.info(
                    "CANDIDATE_STARTED | variant=%s | seed=%d | repetition=%d | pid=%d | command=%s",
                    variant["label"],
                    entry["seed"],
                    entry["repetition"],
                    process.pid,
                    entry["command"],
                )
                write_json(sweep_dir / "sweep_status.json", public(status))
                # Distinct run_<timestamp> names need launches at least a second apart.
                time.sleep(1.1)
            time.sleep(POLL_SECONDS)
            for pid, (process, entry) in list(running.items()):
                refresh_entry(entry, sweep_dir)
                if process.poll() is None:
                    continue
                del running[pid]
                refresh_entry(entry, sweep_dir)
                run_status_file = (
                    sweep_dir / entry["run_status"] if entry["run_status"] else None
                )
                worker_status = (
                    read_json(run_status_file)["status"]
                    if run_status_file and run_status_file.is_file()
                    else None
                )
                if (
                    process.returncode == 0
                    and worker_status == "COMPLETED"
                    and (sweep_dir / entry["metrics_path"]).is_file()
                ):
                    entry["status"] = "COMPLETED"
                    entry.pop("progress", None)
                    logger.info(
                        "CANDIDATE_COMPLETED | run_id=%s | variant=%s | seed=%d | metrics=%s",
                        entry["run_id"],
                        entry["_variant"]["label"],
                        entry["seed"],
                        entry["metrics_path"],
                    )
                else:
                    entry["status"] = "FAILED"
                    logger.info(
                        "CANDIDATE_FAILED | run_id=%s | variant=%s | seed=%d | returncode=%s | worker_status=%s | console=%s/console.log",
                        entry["run_id"],
                        entry["_variant"]["label"],
                        entry["seed"],
                        process.returncode,
                        worker_status,
                        entry["_seed_dir"],
                    )
            write_json(sweep_dir / "sweep_status.json", public(status))
            logger.info("SWEEP_PROGRESS | %s", sweep_progress(public(status)))

        n_completed = sum(entry["status"] == "COMPLETED" for entry in runs)
        summaries, aggregates, csv_rows = {}, {}, []
        for variant in variants:
            completed = {
                entry["seed"]: load_metrics(sweep_dir / entry["metrics_path"])
                for entry in runs
                if entry["_variant"] is variant and entry["status"] == "COMPLETED"
            }
            if not completed:
                continue
            aggregate = aggregate_runs(completed)
            aggregates[variant["label"]] = aggregate
            summaries[variant["label"]] = {
                "candidate": " ".join([variant["config"], *variant["extra"]]),
                "seeds_completed": sorted(completed),
                "seeds_planned": args.seeds,
                "coverage": "COMPLETE"
                if len(completed) == len(args.seeds)
                else "PARTIAL",
                "final_metrics": aggregate,
            }
            for metric, values in aggregate.items():
                csv_rows.append(
                    [
                        variant["label"],
                        metric,
                        values["mean"],
                        values["std"],
                        values["count"],
                    ]
                )
        coverage_complete = n_completed == len(runs)
        selection = None
        if args.select_metric:
            selection = {
                "metric": args.select_metric,
                "direction": args.direction,
                "tie_tolerance": args.tie_tolerance,
                "aggregation": "mean over seeds",
                "selected": select_candidates(
                    aggregates, args.select_metric, args.direction, args.tie_tolerance
                )
                if coverage_complete
                else [],
            }
            status["selected_candidates"] = selection["selected"]
        if summaries:
            with (sweep_dir / "summary.csv").open("w", encoding="utf-8") as handle:
                handle.write("candidate,metric,mean,std,count\n")
                for row in csv_rows:
                    handle.write(
                        ",".join(
                            repr(value) if isinstance(value, float) else str(value)
                            for value in row
                        )
                        + "\n"
                    )
            write_json(
                sweep_dir / "summary.json",
                {
                    "sweep_id": sweep_id,
                    "expected_runs": len(runs),
                    "completed_runs": n_completed,
                    "coverage": "COMPLETE" if coverage_complete else "PARTIAL",
                    "selection": selection,
                    "variants": summaries,
                },
            )
            status["summary_path"] = "summary.json"
        status["completed_at"] = utc_now()
        if n_completed == len(runs):
            status["status"] = "COMPLETED"
            write_json(sweep_dir / "sweep_status.json", public(status))
            logger.info(
                "SWEEP_COMPLETED | summary=summary.json | selected=%s",
                ",".join(status["selected_candidates"]) or "none (repetition sweep)",
            )
        elif n_completed:
            status["status"] = "PARTIAL"
            write_json(sweep_dir / "sweep_status.json", public(status))
            logger.info(
                "SWEEP_PARTIAL | summary=summary.json | completed=%d/%d",
                n_completed,
                len(runs),
            )
        else:
            raise RuntimeError("No sweep run completed")
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(sweep_dir / "sweep_status.json", public(status))
        logger.exception("SWEEP_FAILED | sweep_id=%s", sweep_id)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
