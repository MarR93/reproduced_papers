"""Generalization gap against N, one series per (sweep, n): qubit vs photonic.

Each ``--series LABEL DIR N_QUBITS`` reads the completed runs of one sweep
whose ``metrics.json`` has ``n_qubits == N_QUBITS`` and plots the mean ± sample
std over seeds of ``final.generalization_gap_loss`` (test − train Eq. 12
loss) against ``n_train``. Used for the Phase 4 comparison of the paper's
qubit QCNN with the MerLin photonic models; the table is also written to
``results/<name>.json``.

Usage, from the paper folder::

    python utils/plot_gap_by_model.py \\
        --series "qubit QCNN, n=8" outdir/sweeps/<e1s> 8 \\
        --series "photonic dense, n=8" outdir/sweeps/<merlin_dense> 8 \\
        --name phase4_gap --scope "partial: 5 seeds"
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT_DIR.parents[1]), str(PROJECT_DIR)]

from lib.plotting import (  # noqa: E402
    MARKERS,
    SERIES_COLORS,
    new_axes,
    save_figure,
    stamp_scope,
)
from lib.summary import load_metrics  # noqa: E402


def gap_series(sweep_dir: Path, n_qubits: int) -> list[dict]:
    """Mean and sample std of the loss gap per N for one n."""
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    gaps: dict[int, list[float]] = defaultdict(list)
    for run in status["runs"]:
        if run["status"] != "COMPLETED":
            continue
        metrics = load_metrics(sweep_dir / run["metrics_path"])
        if metrics["n_qubits"] == n_qubits:
            gaps[metrics["n_train"]].append(metrics["final"]["generalization_gap_loss"])
    if not gaps:
        raise ValueError(f"No completed runs with n_qubits={n_qubits} in {sweep_dir}")
    return [
        {
            "n_train": n_train,
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "runs": len(values),
        }
        for n_train, values in sorted(gaps.items())
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--series",
        nargs=3,
        action="append",
        required=True,
        metavar=("LABEL", "DIR", "N_QUBITS"),
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--scope", required=True)
    args = parser.parse_args(argv)
    if len(args.series) > len(SERIES_COLORS):
        raise ValueError(f"At most {len(SERIES_COLORS)} series per figure")

    figure, axes = new_axes()
    table = {}
    for index, (label, directory, n_qubits) in enumerate(args.series):
        rows = gap_series(Path(directory), int(n_qubits))
        table[label] = rows
        offset = 1.0 + 0.04 * (index - (len(args.series) - 1) / 2)
        axes.errorbar(
            np.array([row["n_train"] for row in rows], dtype=float) * offset,
            [row["mean"] for row in rows],
            yerr=[row["std"] or 0.0 for row in rows],
            color=SERIES_COLORS[index],
            marker=MARKERS[index],
            markersize=7,
            linewidth=2,
            capsize=3,
            label=label,
        )
    all_n = sorted({row["n_train"] for rows in table.values() for row in rows})
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xticks(all_n, [str(n) for n in all_n])
    axes.minorticks_off()
    axes.set_xlabel("Training-set size N")
    axes.set_ylabel("Generalization gap (test loss − train loss)")
    axes.set_title("Generalization gap vs N: qubit QCNN and MerLin adaptations")
    axes.legend(frameon=False, fontsize=8)
    stamp_scope(figure, args.scope)
    paths = save_figure(figure, f"{args.name}.png", [PROJECT_DIR / "results"])
    (PROJECT_DIR / "results" / f"{args.name}.json").write_text(
        json.dumps(table, indent=2) + "\n"
    )
    print(json.dumps(table, indent=2))
    print("saved", *paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
