"""Full-kernel training loss at theta_init, theta_stop and theta_final of every run.

Diagnostic for the Phase 4 Coset gap (LOG.md): when a sub-kernel run stops
near chance test ROC AUC, did it fail to lower the full-kernel SVC dual loss
(the paper's objective on all m points), or did it lower it without improving
the test metric? Rebuilds each run's kernel through ``lib.runner._build_kernels``
and evaluates ``svc_dual_loss`` on the full training kernel.

Writes ``results/<sweep_name>/full_kernel_loss.csv`` (one row per cell, means
over seeds) and prints it.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/diagnose_subkernel_full_loss.py \
        papers/QKA_subsampling/outdir/sweep_<id> [...]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parents[1]
sys.path.insert(0, str(PAPER_DIR))

from lib.data import load_dataset  # noqa: E402
from lib.kernel_training import svc_dual_loss  # noqa: E402
from lib.runner import _build_kernels, _complex_dtype  # noqa: E402


def run_losses(run_dir: Path) -> tuple[tuple, dict]:
    cfg = json.loads((run_dir / "config_snapshot.json").read_text())
    cfg["data_root"] = str(REPO_ROOT / "data")
    cfg["kernel"].setdefault("backend", "statevector")
    metrics = json.loads((run_dir / "metrics.json").read_text())
    splits = load_dataset(cfg, int(cfg["seed"]))
    kernel, _, _ = _build_kernels(cfg["kernel"], _complex_dtype(cfg))
    prepared = kernel.prepare(splits.train_features)
    trajectory = np.load(run_dir / "trajectory.npz")
    thetas = {
        "init": trajectory["theta_init"],
        "stop": trajectory["thetas"][int(trajectory["stop_index"])],
        "final": trajectory["theta_final"],
    }
    svc_c = float(cfg["training"]["loss_svc_c"])
    training = metrics["training"]
    key = (
        metrics["kernel"]["ansatz"],
        "full" if training["is_full_kernel"] else training["subkernel_size"],
        training["num_subkernels"],
    )
    losses = {
        name: svc_dual_loss(kernel.matrix(prepared, theta), splits.train_labels, svc_c)
        for name, theta in thetas.items()
    }
    losses["test_roc_auc"] = metrics["evaluation"]["trained_at_stop"]["roc_auc"]
    return key, losses


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dirs", type=Path, nargs="+")
    args = parser.parse_args()
    for sweep_dir in args.sweep_dirs:
        status = json.loads((sweep_dir / "sweep_status.json").read_text())
        name = status["spec"]["name"]
        cells = defaultdict(list)
        for run_dir in sorted(sweep_dir.glob("runs/*/run_*")):
            key, losses = run_losses(run_dir)
            cells[key].append(losses)
        rows = []
        for (ansatz, k, s), runs in sorted(
            cells.items(),
            key=lambda kv: (
                kv[0][0],
                kv[0][1] != "full",
                -int(kv[0][1]) if kv[0][1] != "full" else 0,
                kv[0][2],
            ),
        ):
            rows.append(
                {
                    "ansatz": ansatz,
                    "k": k,
                    "s": s,
                    "seeds": len(runs),
                    "full_loss_init": round(
                        statistics.mean(r["init"] for r in runs), 3
                    ),
                    "full_loss_stop": round(
                        statistics.mean(r["stop"] for r in runs), 3
                    ),
                    "full_loss_final": round(
                        statistics.mean(r["final"] for r in runs), 3
                    ),
                    "test_roc_auc_stop": round(
                        statistics.mean(r["test_roc_auc"] for r in runs), 3
                    ),
                }
            )
        out = PAPER_DIR / "results" / name / "full_kernel_loss.csv"
        with out.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"== {name}")
        for row in rows:
            print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
