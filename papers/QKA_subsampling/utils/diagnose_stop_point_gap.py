"""Gap diagnosis: are the paper's low sub-kernel ROC AUC values early stopping points?

For each SPSA sub-kernel cell, the paper's query count implies a stopping
iteration under the per-evaluation ``s * k**2`` convention (see
``utils/diagnose_query_gap.py``): ``(queries + k) / (s * k**2) / 3``, since SPSA
records 3 loss evaluations per iteration. This script reads every reproduced
run's ``trajectory_eval.csv`` (test ROC AUC at checkpoints) and reports the
reproduced test ROC AUC at the checkpoint nearest that iteration, min and max
over seeds, next to the paper value and the reproduced value at our own
stopping point.

Writes ``results/gap_diagnosis/stop_point_<sweep_name>.csv`` and ``.md``.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/diagnose_stop_point_gap.py \
        papers/QKA_subsampling/outdir/sweep_<id>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_with_paper import _sweep_key  # noqa: E402
from plot_style import PAPER_DIR  # noqa: E402

SPSA_EVALS_PER_ITERATION = 3
OUT_DIR = PAPER_DIR / "results" / "gap_diagnosis"


def nearest_checkpoint_roc(path: Path, iteration: float) -> float:
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    best = min(rows, key=lambda row: abs(int(row["iteration"]) - iteration))
    return float(best["roc_auc"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dir", type=Path)
    args = parser.parse_args()
    sweep_dir = args.sweep_dir.resolve()
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    name = status["spec"]["name"]
    dataset, optimizer = _sweep_key(name)
    if optimizer != "SPSA":
        raise ValueError(
            f"{name}: the evaluations-per-iteration mapping is defined for SPSA only"
        )
    with (PAPER_DIR / "results" / "paper_tables.csv").open() as handle:
        paper = {
            (r["ansatz"], int(r["k"]), int(r["s"])): r
            for r in csv.DictReader(handle)
            if r["dataset"] == dataset
            and r["optimizer"] == optimizer
            and r["is_full_kernel"] != "True"
        }
    with (sweep_dir / "summary.csv").open() as handle:
        summary = {r["run_label"]: r for r in csv.DictReader(handle)}
    runs = defaultdict(list)
    for entry in status["runs"]:
        if entry["status"] != "COMPLETED":
            continue
        candidate = entry["candidate"]
        if candidate["subkernel_size"] == "full":
            continue
        key = (
            candidate["ansatz"],
            int(candidate["subkernel_size"]),
            int(candidate["num_subkernels"]),
        )
        if key in paper:
            runs[key].append(entry)
    rows = []
    for key in sorted(runs):
        ansatz, k, s = key
        paper_row = paper[key]
        evaluations = (float(paper_row["queries"]) + k) / (s * k * k)
        paper_iteration = evaluations / SPSA_EVALS_PER_ITERATION
        at_paper_stop = [
            nearest_checkpoint_roc(
                sweep_dir / e["run_dir"] / "trajectory_eval.csv", paper_iteration
            )
            for e in runs[key]
        ]
        at_our_stop = [float(summary[e["run_label"]]["roc_auc"]) for e in runs[key]]
        paper_roc = float(paper_row["roc_auc"])
        rows.append(
            {
                "ansatz": ansatz,
                "k": k,
                "s": s,
                "paper_roc_auc": paper_roc,
                "paper_implied_stop_iteration": round(paper_iteration, 1),
                "ours_at_paper_stop_min": round(min(at_paper_stop), 4),
                "ours_at_paper_stop_max": round(max(at_paper_stop), 4),
                "paper_in_range_at_paper_stop": min(at_paper_stop)
                <= paper_roc
                <= max(at_paper_stop),
                "ours_at_our_stop_min": round(min(at_our_stop), 4),
                "ours_at_our_stop_max": round(max(at_our_stop), 4),
                "paper_in_range_at_our_stop": min(at_our_stop)
                <= paper_roc
                <= max(at_our_stop),
            }
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / f"stop_point_{name}.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        f"# {name}: paper ROC AUC vs reproduced test ROC AUC at the paper's implied stop",
        "",
        "| ansatz | k | s | paper ROC AUC | paper stop it. | ours at paper stop [min, max] | in |"
        " ours at our stop [min, max] | in |",
        "|---|---:|---:|---:|---:|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['ansatz']} | {r['k']} | {r['s']} | {r['paper_roc_auc']} | "
            f"{r['paper_implied_stop_iteration']} | "
            f"[{r['ours_at_paper_stop_min']}, {r['ours_at_paper_stop_max']}] | "
            f"{r['paper_in_range_at_paper_stop']} | "
            f"[{r['ours_at_our_stop_min']}, {r['ours_at_our_stop_max']}] | "
            f"{r['paper_in_range_at_our_stop']} |"
        )
    inside_paper = sum(r["paper_in_range_at_paper_stop"] for r in rows)
    inside_ours = sum(r["paper_in_range_at_our_stop"] for r in rows)
    lines += [
        "",
        f"Paper value inside reproduced seed range: {inside_paper}/{len(rows)} cells at the "
        f"paper's implied stop, {inside_ours}/{len(rows)} at our own stop.",
    ]
    (OUT_DIR / f"stop_point_{name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
