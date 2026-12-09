"""Split the QCNN train-test loss gap into in-distribution and shift parts.

Training points are drawn away from the phase boundaries (margin 0.5) and test
points uniformly, so the reported gap mixes generalization under the training
distribution with a difference between the test and training distributions
(:func:`lib.summary.decompose_loss_gap`). Two steps, from the paper folder:

``score`` rebuilds each run's test split with the repository loader, loads the
final QCNN angles from ``checkpoints.pt``, and stores the per-point test loss
and boundary distance in one ``.npz`` per sweep. The recomputed mean test loss
must match the stored ``final.test_loss`` to ``--tolerance`` (default 1e-3;
observed <= 1.2e-16 in every stored qubit QCNN run). The tolerance allows for
the eigensolver returning another vector of a near-degenerate ground space
when states are recomputed rather than read from the ground-state cache::

    python utils/gap_decomposition.py score outdir/sweeps/<sweep> \\
        --output outdir/analysis/gap_decomposition/<sweep>.npz

``summarize`` reads the ``.npz`` files, prints and writes per-cell means and a
two-way bootstrap (2000 draws, generator seed 0) that resamples seeds jointly
across every N and n of a sweep (training sets are nested across N and shared
across n for one seed) and test points jointly across runs (one fixed test
sample is shared by every run). Every cell of a sweep is evaluated on the same
draw, so differences between cells of one sweep are paired; ``contrasts``
reports the paired difference between qubit numbers at equal N and margin.
Contrasts between different sweeps are not computed. Resampling test points
only captures test-sample noise; with 3-5 seeds the seed resampling has few
distinct outcomes and the intervals are optimistic, so they do not replace
more independent training seeds. Exponents ``gap ~ N^b`` are fitted on cell
means and are descriptive: they do not test the rate of an upper bound::

    python utils/gap_decomposition.py summarize outdir/analysis/gap_decomposition/*.npz \\
        --output results/gap_decomposition.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT_DIR.parents[1]), str(PROJECT_DIR)]

from lib.data import build_cluster_dataset  # noqa: E402
from lib.hamiltonian import distance_to_boundary  # noqa: E402
from lib.qcnn import QCNN  # noqa: E402
from lib.summary import decompose_loss_gap, load_metrics  # noqa: E402

BOOTSTRAP_DRAWS = 2000
SCORE_CHUNK = 50


def score_run(run_dir: Path, tolerance: float) -> dict:
    """Per-point test loss and boundary distance of one completed QCNN run."""
    config = json.loads((run_dir / "config_snapshot.json").read_text())
    metrics = load_metrics(run_dir / "metrics.json")
    dataset = build_cluster_dataset(config, "test")
    checkpoints = torch.load(run_dir / "checkpoints.pt", weights_only=True)
    n_qubits = int(config["data"]["n_qubits"])
    model = QCNN(
        n_qubits,
        share_gates=bool(config["model"]["share_gates"]),
        generator=torch.Generator().manual_seed(0),
    )
    labels = torch.as_tensor(dataset.labels)
    losses = []
    with torch.no_grad():
        model.angles.copy_(checkpoints["angles"][-1].view_as(model.angles))
        for start in range(0, len(dataset), SCORE_CHUNK):
            stop = min(start + SCORE_CHUNK, len(dataset))
            states = torch.stack([dataset[index][0] for index in range(start, stop)])
            probabilities = model(states)
            losses.append(
                probabilities.gather(1, labels[start:stop].view(-1, 1)).squeeze(1)
            )
    losses = torch.cat(losses).numpy()
    stored = float(metrics["final"]["test_loss"])
    mismatch = abs(float(losses.mean()) - stored)
    if mismatch > tolerance:
        raise ValueError(
            f"{run_dir}: recomputed test loss differs from metrics.json by {mismatch:.2e}"
        )
    distances = np.array(
        [distance_to_boundary(a, b) for a, b in zip(dataset.j1, dataset.j2)]
    )
    return {
        "n_qubits": n_qubits,
        "n_train": int(config["data"]["n_train"]),
        "seed": int(config["seed"]),
        "margin": float(config["data"]["boundary_margin"]),
        "train_loss": float(metrics["final"]["train_loss"]),
        "losses": losses,
        "distances": distances,
        "mismatch": mismatch,
    }


def score(sweep_dir: Path, output: Path, tolerance: float) -> None:
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    runs = []
    for entry in status["runs"]:
        if entry["status"] != "COMPLETED":
            raise ValueError(f"{sweep_dir}: run {entry} is not COMPLETED")
        run_dir = (sweep_dir / entry["metrics_path"]).parent
        runs.append(score_run(run_dir, tolerance))
        print(
            f"scored {run_dir.relative_to(sweep_dir)} (mismatch {runs[-1]['mismatch']:.1e})"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    keys = ("n_qubits", "n_train", "seed", "margin", "train_loss", "mismatch")
    np.savez_compressed(
        output,
        sweep=sweep_dir.name,
        **{key: np.array([run[key] for run in runs]) for key in keys},
        losses=np.stack([run["losses"] for run in runs]),
        distances=np.stack([run["distances"] for run in runs]),
    )


def _cell_means(data, seeds, test_index) -> dict:
    """Mean (reported, in-distribution, shift) per (n, N, margin) cell."""
    per_cell = defaultdict(dict)
    for row in range(len(data["seed"])):
        parts = decompose_loss_gap(
            data["losses"][row][test_index],
            data["distances"][row][test_index],
            float(data["train_loss"][row]),
            float(data["margin"][row]),
        )
        cell = (
            int(data["n_qubits"][row]),
            int(data["n_train"][row]),
            float(data["margin"][row]),
        )
        per_cell[cell][int(data["seed"][row])] = (
            parts["reported"],
            parts["in_distribution"],
            parts["shift"],
            parts["retained"],
        )
    return {
        cell: np.mean([values[seed][:3] for seed in seeds if seed in values], axis=0)
        for cell, values in per_cell.items()
    } | {("raw",): per_cell}


def _exponent(sizes: list[int], means: list[float]) -> float:
    means = np.asarray(means)
    if (means <= 0).any():
        return float("nan")
    return float(np.polyfit(np.log(sizes), np.log(means), 1)[0])


def summarize_sweep(data) -> dict:
    seeds = sorted({int(seed) for seed in data["seed"]})
    n_test = data["losses"].shape[1]
    point = _cell_means(data, seeds, np.arange(n_test))
    raw = point.pop(("raw",))
    rng = np.random.default_rng(0)
    draws = defaultdict(list)
    for _ in range(BOOTSTRAP_DRAWS):
        test_index = rng.integers(0, n_test, n_test)
        seed_draw = list(rng.choice(seeds, len(seeds)))
        means = _cell_means(data, seed_draw, test_index)
        means.pop(("raw",))
        for cell, value in means.items():
            draws[cell].append(value)
    cells = []
    for cell in sorted(point):
        sample = np.asarray(draws[cell])
        per_seed = raw[cell]
        cells.append(
            {
                "n_qubits": cell[0],
                "n_train": cell[1],
                "margin": cell[2],
                "seeds": sorted(per_seed),
                "retained_test_points": int(next(iter(per_seed.values()))[3]),
                "test_points": int(n_test),
                "gap_reported": float(point[cell][0]),
                "gap_in_distribution": float(point[cell][1]),
                "gap_in_distribution_ci95": np.percentile(
                    sample[:, 1], [2.5, 97.5]
                ).tolist(),
                "shift": float(point[cell][2]),
                "shift_ci95": np.percentile(sample[:, 2], [2.5, 97.5]).tolist(),
                "seeds_with_negative_in_distribution_gap": int(
                    sum(values[1] < 0 for values in per_seed.values())
                ),
            }
        )
    exponents = []
    for n_qubits, margin in sorted({(cell[0], cell[2]) for cell in point}):
        group = sorted(
            (cell for cell in point if cell[0] == n_qubits and cell[2] == margin),
            key=lambda c: c[1],
        )
        if len(group) < 2:
            continue
        sizes = [cell[1] for cell in group]
        for index, name in ((0, "reported"), (1, "in_distribution")):
            boot = np.array(
                [
                    _exponent(sizes, [draws[cell][b][index] for cell in group])
                    for b in range(BOOTSTRAP_DRAWS)
                ]
            )
            finite = boot[np.isfinite(boot)]
            exponents.append(
                {
                    "n_qubits": n_qubits,
                    "margin": margin,
                    "gap": name,
                    "n_train_values": sizes,
                    "exponent": _exponent(
                        sizes, [point[cell][index] for cell in group]
                    ),
                    "ci95": np.percentile(finite, [2.5, 97.5]).tolist()
                    if len(finite)
                    else None,
                    "undefined_fraction": float(1 - len(finite) / BOOTSTRAP_DRAWS),
                }
            )
    contrasts = []
    for first, second in (
        (a, b)
        for a in sorted(point)
        for b in sorted(point)
        if a[1:] == b[1:] and a[0] < b[0]
    ):
        for index, name in ((0, "reported"), (1, "in_distribution")):
            difference = (
                np.array(draws[first])[:, index] - np.array(draws[second])[:, index]
            )
            contrasts.append(
                {
                    "n_train": first[1],
                    "margin": first[2],
                    "n_qubits_pair": [first[0], second[0]],
                    "gap": name,
                    "difference": float(point[first][index] - point[second][index]),
                    "ci95": np.percentile(difference, [2.5, 97.5]).tolist(),
                }
            )
    return {
        "sweep": str(data["sweep"]),
        "runs": int(len(data["seed"])),
        "max_test_loss_mismatch": float(np.max(data["mismatch"])),
        "bootstrap": {
            "draws": BOOTSTRAP_DRAWS,
            "generator_seed": 0,
            "resampled": "seeds (jointly over all cells of the sweep) and test points (jointly over all runs)",
            "interval": "percentile 2.5-97.5",
        },
        "cells": cells,
        "exponents": exponents,
        "contrasts": contrasts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    score_parser = commands.add_parser("score")
    score_parser.add_argument("sweep_dir", type=Path)
    score_parser.add_argument("--output", type=Path, required=True)
    score_parser.add_argument("--tolerance", type=float, default=1e-3)
    summary_parser = commands.add_parser("summarize")
    summary_parser.add_argument("scores", type=Path, nargs="+")
    summary_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "score":
        score(args.sweep_dir, args.output, args.tolerance)
        return 0
    results = [summarize_sweep(np.load(path)) for path in args.scores]
    text = json.dumps(results, indent=2)
    print(text)
    args.output.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
