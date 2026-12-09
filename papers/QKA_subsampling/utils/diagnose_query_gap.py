"""Gap diagnosis F8: which query-counting convention reproduces the paper's speed-ups?

The paper defines speed-up as full-kernel queries / sub-kernel queries to the
stopping point, with "queries per iteration multiplied by the number of
iterations" (Sec. 3). It does not state the per-evaluation cost. This script
tests two conventions against the paper's App. E tables
(``results/paper_tables.csv``, from ``utils/compare_with_paper.py``):

``square``
    One loss evaluation of s sub-kernels of size k costs s * k**2 queries; the
    full kernel costs m**2. This is the method as described and as implemented
    in the authors' IEEE2024 notebook (``BatchedSVCLoss`` evaluates
    ``minibatch_size`` = s blocks of ``sub_kernel_size`` = k per call).
``block``
    One sub-kernel loss evaluation costs m * k queries (all m / k blocks of
    size k, independent of s); the full kernel costs m**2.

Part 1 inverts the paper's own counts: implied evaluations = queries / cost.
Under ``square`` an implied count above ``maxiter * evals_per_iteration`` is
impossible. Part 2 recomputes the reproduced per-seed paired speed-ups under
both conventions from each sweep's ``summary.csv`` (evaluations to stop =
``queries_square_to_stop / (s * k**2)``) and reports whether the paper value
lies inside the reproduced seed range.

Writes ``results/gap_diagnosis/paper_implied_evaluations.csv``,
``results/gap_diagnosis/speedup_conventions.csv`` and a ``.md`` summary.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/diagnose_query_gap.py \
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_with_paper import _sweep_key  # noqa: E402
from plot_style import PAPER_DIR  # noqa: E402

OUT_DIR = PAPER_DIR / "results" / "gap_diagnosis"
# Loss evaluations per optimiser iteration in our implementation (LOG.md,
# Phase 02): SPSA = 2 perturbed + 1 recorded loss.
SPSA_EVALS_PER_ITERATION = 3
PAPER_MAXITER = {"zz": 200, "coset": 400, "bracs_af_vs_d": 400, "bracs_nbu_vs_afd": 400}
SWEEP_DATASET = {
    "zz": "zz",
    "coset": "coset",
    "bracs_af_vs_d": "bracs_af_vs_d",
    "bracs_nbu_vs_afd": "bracs_nbu_vs_afd",
}


def read_paper_rows() -> list[dict]:
    with (PAPER_DIR / "results" / "paper_tables.csv").open() as handle:
        return list(csv.DictReader(handle))


def paper_full_size(rows: list[dict], dataset: str) -> int:
    sizes = {
        int(r["k"])
        for r in rows
        if r["dataset"] == dataset and r["is_full_kernel"] == "True"
    }
    if len(sizes) != 1:
        raise ValueError(f"expected one full-kernel size for {dataset}, got {sizes}")
    return sizes.pop()


def implied_evaluations(rows: list[dict]) -> list[dict]:
    """Invert each paper query count under both conventions."""
    out = []
    for row in rows:
        dataset, k, s = row["dataset"], int(row["k"]), int(row["s"])
        m = paper_full_size(rows, dataset)
        queries = float(row["queries"])
        full = row["is_full_kernel"] == "True"
        square = queries / (m * m if full else s * k * k)
        block = queries / (m * m if full else m * k)
        bound = PAPER_MAXITER[dataset] * SPSA_EVALS_PER_ITERATION
        out.append(
            {
                "dataset": dataset,
                "optimizer": row["optimizer"],
                "ansatz": row["ansatz"],
                "k": "full" if full else k,
                "s": s,
                "paper_queries": int(queries),
                "implied_evals_square": round(square, 2),
                "implied_evals_block": round(block, 2),
                "spsa_square_exceeds_maxiter_bound": (
                    row["optimizer"] == "SPSA" and not full and square > bound
                ),
            }
        )
    return out


def sweep_speedups(sweep_dir: Path, paper_rows: list[dict]) -> list[dict]:
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    name = status["spec"]["name"]
    dataset_key, optimizer = _sweep_key(name)
    dataset = SWEEP_DATASET[dataset_key]
    with (sweep_dir / "summary.csv").open() as handle:
        runs = [r for r in csv.DictReader(handle) if r["status"] == "COMPLETED"]
    full_evals: dict[tuple[str, str], float] = {}
    by_cell: dict[tuple[str, int, int], list[tuple[str, float]]] = defaultdict(list)
    m_values = {int(r["num_train"]) for r in runs}
    if len(m_values) != 1:
        raise ValueError(f"{name}: expected one training-set size, got {m_values}")
    m = m_values.pop()
    for run in runs:
        s = int(run["num_subkernels"])
        # summary.csv records the full kernel as subkernel_size = m.
        k = int(run["subkernel_size"])
        evals = float(run["queries_square_to_stop"]) / (s * k * k)
        if k == m:
            full_evals[(run["ansatz"], run["seed"])] = evals
        else:
            by_cell[(run["ansatz"], k, s)].append((run["seed"], evals))
    paper = {
        (r["ansatz"], int(r["k"]), int(r["s"])): float(r["speedup"])
        for r in paper_rows
        if r["dataset"] == dataset
        and r["optimizer"].upper() == optimizer.upper()
        and r["is_full_kernel"] != "True"
    }
    out = []
    for (ansatz, k, s), seeds in sorted(by_cell.items()):
        square, block = [], []
        for seed, evals in seeds:
            full = full_evals[(ansatz, seed)]
            square.append(full * m * m / (evals * s * k * k))
            block.append(full * m * m / (evals * m * k))
        paper_value = paper.get((ansatz, k, s))
        row = {
            "sweep": name,
            "ansatz": ansatz,
            "k": k,
            "s": s,
            "m": m,
            "seeds": len(seeds),
            "paper_speedup": paper_value,
        }
        for label, values in (("square", square), ("block", block)):
            row[f"{label}_median"] = round(statistics.median(values), 2)
            row[f"{label}_min"] = round(min(values), 2)
            row[f"{label}_max"] = round(max(values), 2)
            row[f"paper_in_{label}_range"] = (
                None
                if paper_value is None
                else min(values) <= paper_value <= max(values)
            )
        out.append(row)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dirs", type=Path, nargs="+")
    args = parser.parse_args()
    paper_rows = read_paper_rows()
    implied = implied_evaluations(paper_rows)
    write_csv(OUT_DIR / "paper_implied_evaluations.csv", implied)
    speedups = [
        row
        for sweep in args.sweep_dirs
        for row in sweep_speedups(sweep.resolve(), paper_rows)
    ]
    write_csv(OUT_DIR / "speedup_conventions.csv", speedups)

    lines = ["# Query-convention diagnosis (F8)", ""]
    lines.append("## Paper counts inverted (SPSA sub-kernel rows)")
    lines.append("")
    lines.append(
        "| dataset | count | square-convention evals: min–max | > maxiter×3 bound |"
    )
    lines.append("|---|---:|---|---:|")
    for dataset in PAPER_MAXITER:
        sub = [
            r
            for r in implied
            if r["dataset"] == dataset and r["optimizer"] == "SPSA" and r["k"] != "full"
        ]
        values = [r["implied_evals_square"] for r in sub]
        over = sum(r["spsa_square_exceeds_maxiter_bound"] for r in sub)
        lines.append(
            f"| {dataset} | {len(sub)} | {min(values):.0f}–{max(values):.0f} | {over}/{len(sub)} |"
        )
    lines.append("")
    lines.append("## Reproduced per-seed speed-ups under both conventions")
    lines.append("")
    lines.append(
        "| sweep | ansatz | k | s | paper | square median [min, max] | in range |"
        " block median [min, max] | in range |"
    )
    lines.append("|---|---|---:|---:|---:|---|---|---|---|")
    for r in speedups:
        lines.append(
            f"| {r['sweep']} | {r['ansatz']} | {r['k']} | {r['s']} | {r['paper_speedup']} | "
            f"{r['square_median']} [{r['square_min']}, {r['square_max']}] | "
            f"{r['paper_in_square_range']} | "
            f"{r['block_median']} [{r['block_min']}, {r['block_max']}] | "
            f"{r['paper_in_block_range']} |"
        )
    (OUT_DIR / "query_convention.md").write_text("\n".join(lines) + "\n")
    print(OUT_DIR / "query_convention.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
