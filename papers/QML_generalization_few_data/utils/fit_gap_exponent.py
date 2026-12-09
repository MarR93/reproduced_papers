"""Fit the exponent b of ``gap ~ N^b`` per sweep, with a bootstrap interval.

Reads ``metrics.json`` of every completed run (``n_train`` and
``final.generalization_gap_loss``), fits ``log gap = a + b log N`` by least
squares over all runs (seeds pooled) and resamples runs with replacement
(2000 draws, fixed generator seed 0) for a 95 % percentile interval. Theorem 1
of the paper bounds the gap by ``O(N^{-1/2})`` up to logs; an exponent at or
below -0.5 is consistent with it, a clearly positive one is not.

Usage, from the paper folder::

    python utils/fit_gap_exponent.py --sweep "S1 n=8" outdir/sweeps/<e1s> \\
        --sweep "S6 n=12" outdir/sweeps/<fig2c> --n-qubits 12
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT_DIR.parents[1]), str(PROJECT_DIR)]

from lib.summary import load_metrics  # noqa: E402

BOOTSTRAP_DRAWS = 2000
GAP_FLOOR = 1e-6


def gap_points(sweep_dir: Path, n_qubits: int | None) -> np.ndarray:
    """``(N, gap)`` rows for the completed runs of one sweep."""
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    rows = []
    for run in status["runs"]:
        if run["status"] != "COMPLETED":
            continue
        metrics = load_metrics(sweep_dir / run["metrics_path"])
        if n_qubits is not None and metrics["n_qubits"] != n_qubits:
            continue
        rows.append((metrics["n_train"], metrics["final"]["generalization_gap_loss"]))
    if not rows:
        raise ValueError(f"No completed runs in {sweep_dir} for n_qubits={n_qubits}")
    return np.asarray(rows, dtype=float)


def fit_exponent(points: np.ndarray, seed: int = 0) -> dict:
    """Least-squares exponent and 95 % bootstrap interval."""
    log_n = np.log(points[:, 0])
    log_gap = np.log(np.maximum(points[:, 1], GAP_FLOOR))
    exponent = float(np.polyfit(log_n, log_gap, 1)[0])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(BOOTSTRAP_DRAWS):
        index = rng.integers(0, len(points), len(points))
        if len(set(points[index, 0])) < 2:
            continue
        draws.append(np.polyfit(log_n[index], log_gap[index], 1)[0])
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "exponent": exponent,
        "ci95": [float(low), float(high)],
        "runs": len(points),
        "n_train_values": sorted({int(n) for n in points[:, 0]}),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--sweep", nargs=2, action="append", required=True, metavar=("LABEL", "DIR")
    )
    parser.add_argument(
        "--n-qubits", type=int, default=None, help="Keep only runs with this n"
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    results = {
        label: fit_exponent(gap_points(Path(directory), args.n_qubits))
        for label, directory in args.sweep
    }
    text = json.dumps(results, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
