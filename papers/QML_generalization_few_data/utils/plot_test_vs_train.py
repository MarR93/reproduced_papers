"""Paper Fig. 2b/2c: test accuracy against training accuracy along optimization.

Every checkpoint of every completed run in the given sweep contributes one
point (training accuracy, test accuracy). Points are colored by candidate
(for example N, or n and N). For each candidate an ordinary least-squares
line ``test = a + b * train`` is fitted to all its checkpoints (seeds
pooled); the slopes are written to ``<name>_slopes.json``. The paper's
reading is that the slope approaches 1 (test tracks train) as N grows.

Usage, from the paper folder::

    python utils/plot_test_vs_train.py outdir/sweeps/<fig2b sweep> --name fig2b \\
        --scope "partial (2000 test points, 3 seeds)"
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


def collect_points(sweep_dir: Path, candidates: list[str] | None) -> dict[str, dict]:
    """Checkpoint (train, test) accuracies per candidate label."""
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    points: dict[str, dict] = {}
    for run in status["runs"]:
        if run["status"] != "COMPLETED":
            continue
        label = Path(run["run_dir"]).parts[0]
        if candidates and label not in candidates:
            continue
        curve = load_metrics(sweep_dir / run["metrics_path"])["checkpoint_curve"]
        entry = points.setdefault(label, {"train": [], "test": [], "seeds": set()})
        entry["train"] += [point["train_accuracy"] for point in curve]
        entry["test"] += [point["test_accuracy"] for point in curve]
        entry["seeds"].add(run["seed"])
    return points


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument(
        "--candidates", nargs="*", default=None, help="Candidate labels, in order"
    )
    args = parser.parse_args(argv)

    points = collect_points(args.sweep_dir, args.candidates)
    labels = args.candidates or sorted(points, key=lambda label: (len(label), label))
    if len(labels) > len(SERIES_COLORS):
        raise ValueError(f"At most {len(SERIES_COLORS)} candidates per figure")
    figure, axes = new_axes()
    slopes = {}
    grid = np.linspace(0, 1, 2)
    for index, label in enumerate(labels):
        train = np.asarray(points[label]["train"])
        test = np.asarray(points[label]["test"])
        slope, intercept = np.polyfit(train, test, 1)
        slopes[label] = {
            "slope": float(slope),
            "intercept": float(intercept),
            "checkpoints": len(train),
            "seeds": sorted(points[label]["seeds"]),
        }
        color = SERIES_COLORS[index]
        axes.scatter(
            train,
            test,
            s=14,
            color=color,
            marker=MARKERS[index],
            alpha=0.55,
            linewidths=0,
            label=f"{label} (slope {slope:.2f})",
        )
        axes.plot(grid, intercept + slope * grid, color=color, linewidth=2)
    axes.plot(
        grid, grid, color="#9c9c9c", linewidth=1, linestyle="--", label="test = train"
    )
    axes.set_xlim(0, 1.02)
    axes.set_ylim(0, 1.02)
    axes.set_xlabel("Training accuracy")
    axes.set_ylabel("Test accuracy")
    axes.set_title("Test vs training accuracy along optimization")
    axes.legend(frameon=False, fontsize=8, loc="lower right")
    stamp_scope(figure, args.scope)
    outputs = [args.sweep_dir, PROJECT_DIR / "results"]
    paths = save_figure(figure, f"{args.name}_test_vs_train.png", outputs)
    for directory in outputs:
        (directory / f"{args.name}_slopes.json").write_text(
            json.dumps(slopes, indent=2) + "\n"
        )
    print(json.dumps(slopes, indent=2))
    print("saved", *paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
