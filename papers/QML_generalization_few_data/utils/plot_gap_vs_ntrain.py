"""Generalization gap (test loss - train loss) against training-set size N.

Reads each sweep's ``summary.json`` (means and sample standard deviations of
``generalization_gap_loss`` over seeds, computed from ``metrics.json``). One
series per sweep; a dashed ``c / sqrt(N)`` guide, anchored at the first
series' smallest N, shows the shape of the paper's bound (Theorem 1 gives no
constant, so the guide's height is arbitrary).

Usage, from the paper folder::

    python utils/plot_gap_vs_ntrain.py --sweep "shared T=5" outdir/sweeps/<e1s> \\
        --sweep "unshared T=19" outdir/sweeps/<e1s_unshared> --name e1s_gap \\
        --scope "preliminary (n = 8, 5 seeds)"
"""

from __future__ import annotations

import argparse
import json
import sys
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


def gap_by_ntrain(sweep_dir: Path, metric: str) -> list[tuple[int, float, float]]:
    """``(N, mean, std)`` per candidate, N read from a run's metrics."""
    summary = json.loads((sweep_dir / "summary.json").read_text())
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    n_train_of = {}
    for run in status["runs"]:
        if run["status"] == "COMPLETED":
            label = Path(run["run_dir"]).parts[0]
            n_train_of[label] = load_metrics(sweep_dir / run["metrics_path"])["n_train"]
    rows = []
    for label, variant in summary["variants"].items():
        values = variant["final_metrics"][metric]
        rows.append((n_train_of[label], values["mean"], values["std"]))
    return sorted(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--sweep", nargs=2, action="append", required=True, metavar=("LABEL", "DIR")
    )
    parser.add_argument("--metric", default="generalization_gap_loss")
    parser.add_argument("--name", required=True)
    parser.add_argument("--scope", required=True)
    args = parser.parse_args(argv)
    if len(args.sweep) > len(SERIES_COLORS):
        raise ValueError(f"At most {len(SERIES_COLORS)} sweeps per figure")

    figure, axes = new_axes()
    table = {}
    for index, (label, directory) in enumerate(args.sweep):
        rows = gap_by_ntrain(Path(directory), args.metric)
        table[label] = [{"n_train": n, "mean": m, "std": s} for n, m, s in rows]
        n_values = np.array([row[0] for row in rows], dtype=float)
        means = np.array([row[1] for row in rows])
        stds = np.array([row[2] for row in rows])
        offset = 1.0 + 0.04 * (index - (len(args.sweep) - 1) / 2)
        axes.errorbar(
            n_values * offset,
            means,
            yerr=stds,
            color=SERIES_COLORS[index],
            marker=MARKERS[index],
            markersize=7,
            linewidth=2,
            capsize=3,
            label=label,
        )
        if index == 0:
            guide_n = np.geomspace(n_values.min(), n_values.max(), 20)
            axes.plot(
                guide_n,
                means[0] * np.sqrt(n_values.min() / guide_n),
                color="#9c9c9c",
                linestyle="--",
                linewidth=1,
                label=r"$\propto 1/\sqrt{N}$ guide",
            )
    axes.set_xscale("log")
    axes.set_yscale("log")
    all_n = sorted({row["n_train"] for rows in table.values() for row in rows})
    axes.set_xticks(all_n, [str(n) for n in all_n])
    axes.minorticks_off()
    axes.set_xlabel("Training-set size N")
    axes.set_ylabel("Generalization gap (test loss − train loss)")
    axes.set_title("Generalization gap vs N (mean ± std over seeds)")
    axes.legend(frameon=False, fontsize=8)
    stamp_scope(figure, args.scope)
    outputs = [PROJECT_DIR / "results"]
    paths = save_figure(figure, f"{args.name}.png", outputs)
    (PROJECT_DIR / "results" / f"{args.name}.json").write_text(
        json.dumps(table, indent=2) + "\n"
    )
    print(json.dumps(table, indent=2))
    print("saved", *paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
