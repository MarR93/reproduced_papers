"""Phase 5 fair-comparison table and claim outcomes (LOG.md "Phase 5 Comparison Plan").

Reads only structured artifacts:

- ``outdir/<sweep>/sweep_status.json`` and ``runs/*/run_*/metrics.json``
  (coverage, wall-clock);
- ``results/<sweep>/grid_table.csv`` (``utils/aggregate_grid.py``: per-cell
  mean/std over seeds, paired bootstrap verdicts vs the full kernel, speed-ups);
- ``results/<sweep>/query_matched_control.csv`` (B3,
  ``utils/query_matched_control.py``);
- ``results/<sweep>/paper_comparison.csv`` (paper-reported values);
- the classical B5 sweeps' ``summary.csv``.

Systems per grid (each a row of the comparison table):

- ``sub-kernel QKA, k >= 8`` and ``sub-kernel QKA, k = 4`` (method; cells pooled);
- ``B1 full-kernel QKA`` (paper's baseline, reproduced);
- ``B2 untrained kernel`` and ``B4 feature map only`` (controls, 0 training queries);
- ``B3 query-matched full kernel`` (ZZ/Coset only);
- ``B5 classical kernel SVC`` (same splits, validation-selected kernel/C/gamma);
- ``paper-reported`` values (provenance: paper, not executed).

Commensurability statuses (assigned before the table, from the plan):

- sub-kernel vs B1, B2, B3, B4 within one grid: COMMENSURABLE (paired by seed);
- QKA vs B5: PARTIALLY_COMMENSURABLE (same splits and metric; B5 tunes kernel
  and gamma, QKA only C, and B5 has no training-query cost);
- MerLin vs MerLin full kernel: COMMENSURABLE; MerLin vs gate:
  PARTIALLY_COMMENSURABLE (same data/protocol, different kernel family and
  parameter count, so accuracy differences are not attributable to sub-sampling);
- ours vs paper-reported: COMMENSURABLE for ZZ/Coset metric agreement (same
  data), INCOMPARABLE for PCam vs BRACS (substitute data); queries only as ratios;
- PEGASOS QKA (B6) and GNN: EVIDENCE_MISSING.

Writes ``results/fair_comparison.csv``, ``results/fair_comparison.md`` and
``results/claim_outcomes.md``.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/fair_comparison.py
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import PAPER_DIR, validity_label  # noqa: E402

OUTDIR = PAPER_DIR / "outdir"
RESULTS_DIR = PAPER_DIR / "results"
MIN_LARGE_K = 8

# (grid sweep, dataset, optimizer, family); classical B5 sweep per dataset.
GRIDS = (
    ("e1_zz_spsa", "zz", "SPSA", "gate"),
    ("e2_zz_adam", "zz", "ADAM", "gate"),
    ("e3_zz_gd", "zz", "GD", "gate"),
    ("e4_coset_spsa", "coset", "SPSA", "gate"),
    ("e5_coset_adam", "coset", "ADAM", "gate"),
    ("e6_coset_gd", "coset", "GD", "gate"),
    ("e7_bracs_af_vs_d_spsa_pcam", "pcam_af_vs_d", "SPSA", "gate"),
    ("e7_bracs_af_vs_d_adam_pcam_reduced", "pcam_af_vs_d", "ADAM", "gate"),
    ("e7_bracs_af_vs_d_gd_pcam_reduced", "pcam_af_vs_d", "GD", "gate"),
    ("e8_bracs_nbu_vs_afd_spsa_pcam", "pcam_nbu_vs_afd", "SPSA", "gate"),
    ("e8_bracs_nbu_vs_afd_adam_pcam_reduced", "pcam_nbu_vs_afd", "ADAM", "gate"),
    ("e8_bracs_nbu_vs_afd_gd_pcam_reduced", "pcam_nbu_vs_afd", "GD", "gate"),
    ("m1_zz_spsa_merlin", "zz", "SPSA", "merlin"),
    ("m2_zz_adam_merlin", "zz", "ADAM", "merlin"),
    ("m3_zz_gd_merlin", "zz", "GD", "merlin"),
    ("m4_coset_spsa_merlin", "coset", "SPSA", "merlin"),
    ("m5_coset_adam_merlin", "coset", "ADAM", "merlin"),
    ("m6_coset_gd_merlin", "coset", "GD", "merlin"),
    ("m7_bracs_af_vs_d_spsa_pcam_merlin", "pcam_af_vs_d", "SPSA", "merlin"),
    ("m8_bracs_nbu_vs_afd_spsa_pcam_merlin", "pcam_nbu_vs_afd", "SPSA", "merlin"),
)
CLASSICAL = {
    "zz": "b5_zz_classical",
    "coset": "b5_coset_classical",
    "pcam_af_vs_d": "b5_bracs_af_vs_d_pcam_classical",
    "pcam_nbu_vs_afd": "b5_bracs_nbu_vs_afd_pcam_classical",
}
SCALING = {"gate": "c3_scaling_zz_spsa", "merlin": "mc3_scaling_zz_spsa_merlin"}
PAPER_ACCURATE_GATE = {g[0] for g in GRIDS[:6]}


# Added after the post-handoff audit (2026-12-09). The outcomes below are kept as
# issued at handoff; this note points readers to the qualifications.
POST_AUDIT_NOTE = (
    "> **Superseded in part (post-handoff audit, 2026-12-09).** These outcomes are"
    " kept as issued at handoff. Every accuracy here is read at the lowest recorded"
    ' loss (a hindsight checkpoint), "queries to stop" is a prefix of the executed'
    " cost, and B3 inherits both. Accuracy at an equal executed budget is unresolved."
    ' 43 of the 48 "equivalent" C1 cells sit at the ROC AUC = 1 ceiling with a'
    " zero-width interval. The two PCam configs are one task at two sample sizes. See"
    ' `README.md`, "Post-Audit Corrections", and `results/post_audit/`.'
)


def read_csv(path: Path) -> list[dict]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def sweep_dir(name: str) -> Path:
    matches = sorted(
        p
        for p in OUTDIR.glob(f"sweep_{name}_2*")
        if json.loads((p / "sweep_status.json").read_text())["spec"]["name"] == name
    )
    if len(matches) != 1:
        raise ValueError(f"expected one sweep dir for {name}, found {matches}")
    return matches[0]


def coverage_and_timing(name: str) -> dict:
    """Planned vs completed runs (from sweep_status.json) and run wall-clock."""
    directory = sweep_dir(name)
    status = json.loads((directory / "sweep_status.json").read_text())
    runs = status["runs"]
    completed = [r for r in runs if r["status"] == "COMPLETED"]
    full, sub = [], []
    for metrics_path in directory.glob("runs/*/run_*/metrics.json"):
        metrics = json.loads(metrics_path.read_text())
        wall = float(metrics["run_wall_time_seconds"])
        training = metrics.get("training")
        if training is None or training["is_full_kernel"]:
            full.append(wall)
        else:
            sub.append(wall)
    if len(full) + len(sub) != len(completed):
        raise ValueError(f"{name}: metrics files do not match completed runs")
    return {
        "directory": directory,
        "status": status,
        "completed": len(completed),
        "expected": len(runs),
        "sweep_status": status["status"],
        "wall_full": statistics.median(full) if full else None,
        "wall_sub": statistics.median(sub) if sub else None,
    }


def fmt_mean_std(rows: list[dict], key: str = "roc_auc") -> str:
    return " / ".join(
        f"{r['ansatz']} {float(r[key + '_mean']):.3f} ± {float(r[key + '_std']):.3f}"
        for r in rows
    )


def cell_summary(cells: list[dict]) -> dict:
    means = [float(r["roc_auc_mean"]) for r in cells]
    speedups = [float(r["speedup_median_paired"]) for r in cells]
    return {
        "roc": f"cell means {min(means):.3f}–{max(means):.3f} ({len(cells)} cells)",
        "equivalent": sum(r["verdict_vs_full"] == "equivalent" for r in cells),
        "lower": sum(r["direction_roc_auc"] == "lower" for r in cells),
        "cells": len(cells),
        "speedup": f"{min(speedups):.1f}–{max(speedups):.1f} "
        f"(median {statistics.median(speedups):.1f})",
        "speedup_above_1": sum(s > 1 for s in speedups),
        "queries": statistics.median(float(r["queries_to_stop_mean"]) for r in cells),
    }


def grid_rows(name: str, dataset: str, optimizer: str, family: str) -> list[dict]:
    info = coverage_and_timing(name)
    grid = read_csv(RESULTS_DIR / name / "grid_table.csv")
    if any(r["status"] != "COMPLETE" for r in grid):
        raise ValueError(f"{name}: grid table has incomplete rows")
    label = validity_label(info["directory"], info["status"])
    if family == "merlin":
        label = f"{label}; simulation"
    trained = [r for r in grid if r["arm"] == "trained_at_stop"]
    full = [r for r in trained if r["k"] == "full"]
    subs = [r for r in trained if r["k"] != "full"]
    large = [r for r in subs if int(r["k"]) >= MIN_LARGE_K]
    small = [r for r in subs if int(r["k"]) < MIN_LARGE_K]
    runs = f"{info['completed']}/{info['expected']}"
    common = {
        "grid": name,
        "dataset": dataset,
        "optimizer": optimizer,
        "family": family,
        "scope": label,
    }
    rows = []
    for title, cells in (
        ("sub-kernel QKA, k ≥ 8", large),
        ("sub-kernel QKA, k = 4", small),
    ):
        if not cells:
            continue
        summary = cell_summary(cells)
        rows.append(
            {
                **common,
                "system": title,
                "role": "method" if family == "gate" else "MerLin adaptation (method)",
                "provenance": "local",
                "runs": runs,
                "roc_auc": summary["roc"],
                "vs_full_equivalent": f"{summary['equivalent']}/{summary['cells']}",
                "vs_full_lower": f"{summary['lower']}/{summary['cells']}",
                "speedup_vs_full": summary["speedup"],
                "queries_to_stop": f"{summary['queries']:.3g} (median cell)",
                "wall_clock_s": f"{info['wall_sub']:.0f} (median sub-kernel run)",
                "comparison_status": "COMMENSURABLE with B1/B2/B3/B4 of this grid",
            }
        )
    rows.append(
        {
            **common,
            "system": "B1 full-kernel QKA",
            "role": "paper baseline (reproduced)"
            if family == "gate"
            else "MerLin full kernel",
            "provenance": "local",
            "runs": runs,
            "roc_auc": fmt_mean_std(full),
            "vs_full_equivalent": "—",
            "vs_full_lower": "—",
            "speedup_vs_full": "1",
            "queries_to_stop": f"{statistics.mean(float(r['queries_to_stop_mean']) for r in full):.3g}",
            "wall_clock_s": f"{info['wall_full']:.0f} (median full-kernel run)",
            "comparison_status": "COMMENSURABLE (reference)",
        }
    )
    for arm, title in (
        ("untrained", "B2 untrained kernel"),
        ("feature_map_only", "B4 feature map only"),
    ):
        arm_rows = [r for r in grid if r["arm"] == arm]
        rows.append(
            {
                **common,
                "system": title,
                "role": "control",
                "provenance": "local (same runs)",
                "runs": runs,
                "roc_auc": fmt_mean_std(arm_rows),
                "vs_full_equivalent": " / ".join(
                    f"{r['ansatz']} {r['verdict_vs_full']}" for r in arm_rows
                ),
                "vs_full_lower": " / ".join(
                    f"{r['ansatz']} {r['direction_roc_auc']}" for r in arm_rows
                ),
                "speedup_vs_full": "0 training queries",
                "queries_to_stop": "0",
                "wall_clock_s": "—",
                "comparison_status": "COMMENSURABLE",
            }
        )
    matched_path = RESULTS_DIR / name / "query_matched_control.csv"
    if matched_path.exists():
        matched = read_csv(matched_path)
        ahead = sum(float(r["paired_difference_mean"]) > 0 for r in matched)
        rows.append(
            {
                **common,
                "system": "B3 query-matched full kernel",
                "role": "control",
                "provenance": "local (B1 trajectory checkpoints)",
                "runs": runs,
                "roc_auc": "cell means "
                f"{min(float(r['query_matched_full_roc_auc_mean']) for r in matched):.3f}–"
                f"{max(float(r['query_matched_full_roc_auc_mean']) for r in matched):.3f}",
                "vs_full_equivalent": "—",
                "vs_full_lower": f"sub-kernel ahead in {ahead}/{len(matched)} cells",
                "speedup_vs_full": "matched (≤ sub-kernel queries)",
                "queries_to_stop": "= sub-kernel budget",
                "wall_clock_s": "—",
                "comparison_status": "COMMENSURABLE (checkpoint granularity favours sub-kernels)",
            }
        )
    return rows


def classical_row(dataset: str) -> dict:
    name = CLASSICAL[dataset]
    info = coverage_and_timing(name)
    summary = [
        r
        for r in read_csv(info["directory"] / "summary.csv")
        if r["status"] == "COMPLETED"
    ]
    roc = [float(r["roc_auc"]) for r in summary]
    return {
        "grid": name,
        "dataset": dataset,
        "optimizer": "—",
        "family": "classical",
        "scope": validity_label(info["directory"], info["status"]),
        "system": "B5 classical kernel SVC",
        "role": "classical baseline (paper protocol)",
        "provenance": "local",
        "runs": f"{info['completed']}/{info['expected']}",
        "roc_auc": f"{statistics.mean(roc):.3f} ± {statistics.stdev(roc):.3f}",
        "vs_full_equivalent": "—",
        "vs_full_lower": "—",
        "speedup_vs_full": "no circuit queries",
        "queries_to_stop": "0",
        "wall_clock_s": f"{info['wall_full']:.0f} (median run, incl. grid search)",
        "comparison_status": "PARTIALLY_COMMENSURABLE (tunes kernel and γ; QKA tunes only C)",
    }


def paper_row(name: str, dataset: str, optimizer: str) -> dict | None:
    path = RESULTS_DIR / name / "paper_comparison.csv"
    if not path.exists():
        return None
    rows = read_csv(path)
    full = [r for r in rows if r["k"] == "full"]
    subs = [r for r in rows if r["k"] != "full"]
    sub_roc = [float(r["paper_roc_auc"]) for r in subs]
    pcam = dataset.startswith("pcam")
    return {
        "grid": name,
        "dataset": dataset,
        "optimizer": optimizer,
        "family": "paper",
        "scope": "paper-reported (BRACS, one run per cell)"
        if pcam
        else "paper-reported (one run per cell)",
        "system": "paper-reported QKA",
        "role": "reference values",
        "provenance": "paper",
        "runs": "1 per cell (no spread reported)",
        "roc_auc": "full "
        + " / ".join(f"{r['ansatz']} {float(r['paper_roc_auc']):.3f}" for r in full)
        + f"; sub {min(sub_roc):.3f}–{max(sub_roc):.3f}",
        "vs_full_equivalent": "—",
        "vs_full_lower": "—",
        "speedup_vs_full": f"{min(float(r['paper_speedup']) for r in subs):.1f}–"
        f"{max(float(r['paper_speedup']) for r in subs):.1f}",
        "queries_to_stop": "paper convention (undefined)",
        "wall_clock_s": "not reported",
        "comparison_status": "INCOMPARABLE (BRACS vs PCam substitute)"
        if pcam
        else "COMMENSURABLE for metric agreement; queries as ratios only",
    }


def scaling_check(name: str) -> dict:
    grid = [
        r
        for r in read_csv(RESULTS_DIR / name / "grid_table.csv")
        if r["arm"] == "trained_at_stop"
    ]

    def m_of(row):
        return int(json.loads(row["group"])["dataset.train_per_class"]) * 2

    full_q = {
        m_of(r): float(r["queries_to_stop_mean"]) for r in grid if r["k"] == "full"
    }
    sub_q = {
        (m_of(r), r["s"]): float(r["queries_to_stop_mean"])
        for r in grid
        if r["k"] == "16"
    }
    largest = max(full_q)
    largest_row = next(
        r for r in grid if r["k"] == "16" and r["s"] == "1" and m_of(r) == largest
    )
    sub_ratio = max(
        max(v for (m, s), v in sub_q.items() if s == key)
        / min(v for (m, s), v in sub_q.items() if s == key)
        for key in {s for _, s in sub_q}
    )
    return {
        "full_growth": full_q[largest] / full_q[min(full_q)],
        "sub_max_ratio": sub_ratio,
        "largest_m_direction": largest_row["direction_roc_auc"],
        "largest_m": largest,
    }


def claim_outcomes(table: list[dict]) -> list[str]:
    def pooled(grids: set[str], key: str) -> tuple[int, int]:
        hit = total = 0
        for name in grids:
            for r in read_csv(RESULTS_DIR / name / "grid_table.csv"):
                if (
                    r["arm"] == "trained_at_stop"
                    and r["k"] != "full"
                    and int(r["k"]) >= MIN_LARGE_K
                ):
                    total += 1
                    hit += key(r)
        return hit, total

    equivalent, total = pooled(
        PAPER_ACCURATE_GATE, lambda r: r["verdict_vs_full"] == "equivalent"
    )
    lower, _ = pooled(PAPER_ACCURATE_GATE, lambda r: r["direction_roc_auc"] == "lower")
    if equivalent / total >= 0.5 and lower / total <= 0.10:
        c1 = "SUPPORTED"
    elif lower / total <= 0.25:
        c1 = "PARTIALLY_SUPPORTED"
    else:
        c1 = "UNSUPPORTED"

    ahead = cells = speed_ok = speed_cells = 0
    for name in PAPER_ACCURATE_GATE:
        for r in read_csv(RESULTS_DIR / name / "query_matched_control.csv"):
            cells += 1
            ahead += float(r["paired_difference_mean"]) >= 0
        for r in read_csv(RESULTS_DIR / name / "grid_table.csv"):
            if r["arm"] == "trained_at_stop" and r["k"] != "full":
                speed_cells += 1
                speed_ok += float(r["speedup_median_paired"]) > 1
    b3_ok = ahead / cells >= 0.75
    speed_rule = speed_ok / speed_cells >= 0.90
    c2 = (
        "SUPPORTED"
        if b3_ok and speed_rule
        else ("PARTIALLY_SUPPORTED" if b3_ok or speed_rule else "UNSUPPORTED")
    )

    gate_scaling = scaling_check(SCALING["gate"])
    merlin_scaling = scaling_check(SCALING["merlin"])
    c3_ok = (
        gate_scaling["sub_max_ratio"] < 3
        and gate_scaling["full_growth"] > 50
        and gate_scaling["largest_m_direction"] != "lower"
    )
    c3 = "SUPPORTED (substitute)" if c3_ok else "PARTIALLY_SUPPORTED"

    separations = []
    for dataset in ("pcam_af_vs_d", "pcam_nbu_vs_afd"):
        classical = statistics.mean(
            float(r["roc_auc"])
            for r in read_csv(
                coverage_and_timing(CLASSICAL[dataset])["directory"] / "summary.csv"
            )
            if r["status"] == "COMPLETED"
        )
        for name, ds, _, family in GRIDS:
            if ds != dataset or family != "gate":
                continue
            grid = read_csv(RESULTS_DIR / name / "grid_table.csv")
            for r in grid:
                if r["k"] == "full" and r["arm"] == "trained_at_stop":
                    fmap = next(
                        x
                        for x in grid
                        if x["ansatz"] == r["ansatz"] and x["arm"] == "feature_map_only"
                    )
                    separations.append(
                        (
                            name,
                            r["ansatz"],
                            float(r["roc_auc_mean"]) - classical,
                            float(r["roc_auc_mean"]) - float(fmap["roc_auc_mean"]),
                        )
                    )
    max_sep = max(max(abs(a), abs(b)) for _, _, a, b in separations)
    c6 = (
        "UNRESOLVED"
        if max_sep <= 0.02
        else "UNRESOLVED (substitute shows a separation; PEGASOS/GNN missing)"
    )

    return [
        "# Claim outcomes (Phase 5, rules frozen in LOG.md 'Phase 5 Comparison Plan')",
        "",
        POST_AUDIT_NOTE,
        "",
        "| Claim | Outcome | Evidence computed by `utils/fair_comparison.py` |",
        "|---|---|---|",
        f"| C1 accuracy kept | {c1} | E1–E6, k ≥ 8 cells: equivalent {equivalent}/{total}, "
        f"lower {lower}/{total} (rule: SUPPORTED needs ≥ 50 % equivalent and ≤ 10 % lower) |",
        f"| C2 fewer queries | {c2} | E1–E6 cells with sub-kernel ≥ B3 query-matched full kernel: "
        f"{ahead}/{cells} ({ahead / cells:.0%}, rule ≥ 75 %); median speed-up > 1: "
        f"{speed_ok}/{speed_cells} ({speed_ok / speed_cells:.0%}, rule ≥ 90 %) |",
        f"| C3 k, s independent of m | {c3} | gate ZZ scaling: full-kernel queries ×{gate_scaling['full_growth']:.0f}, "
        f"k = 16 queries vary ×{gate_scaling['sub_max_ratio']:.2f}, k = 16 s = 1 at m = {gate_scaling['largest_m']}: "
        f"{gate_scaling['largest_m_direction']}; MerLin: ×{merlin_scaling['full_growth']:.0f} vs "
        f"×{merlin_scaling['sub_max_ratio']:.2f}, {merlin_scaling['largest_m_direction']} |",
        f"| C6 QKA vs QFK / classical / PEGASOS / GNN | {c6} | PCam: largest |trained full QKA − B5| or "
        f"|trained − B4| = {max_sep:.3f} ROC AUC (tie tolerance 0.02); PEGASOS and GNN EVIDENCE_MISSING |",
    ]


def main() -> int:
    table = []
    for name, dataset, optimizer, family in GRIDS:
        table.extend(grid_rows(name, dataset, optimizer, family))
        if family == "gate":
            row = paper_row(name, dataset, optimizer)
            if row:
                table.append(row)
    for dataset in CLASSICAL:
        table.append(classical_row(dataset))
    total_expected = 0
    for name in (
        [g[0] for g in GRIDS]
        + list(CLASSICAL.values())
        + list(SCALING.values())
        + ["e4_coset_spsa_code_variant"]
    ):
        info = coverage_and_timing(name)
        if info["completed"] != info["expected"]:
            raise ValueError(f"{name}: {info['completed']}/{info['expected']} runs")
        total_expected += info["expected"]
    with (RESULTS_DIR / "fair_comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    columns = (
        "grid",
        "system",
        "role",
        "provenance",
        "scope",
        "runs",
        "roc_auc",
        "vs_full_equivalent",
        "vs_full_lower",
        "speedup_vs_full",
        "queries_to_stop",
        "wall_clock_s",
        "comparison_status",
    )
    lines = [
        "# Fair comparison (Phase 5)",
        "",
        POST_AUDIT_NOTE,
        "",
        f"Coverage: every included sweep observed complete; {total_expected} runs in all "
        "(QKA grids, scaling, code variant, classical B5). ROC AUC = test ROC AUC from "
        "`predict_proba`; full-kernel and control rows are mean ± std over seeds per ansatz; "
        "sub-kernel rows pool the (k, s) cells. Tie tolerance ±0.02 ROC AUC / ±0.05 F1. "
        "Wall-clock: per-run `perf_counter` timer on a shared 10-core CPU; indicative only.",
        "",
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns),
    ]
    for row in table:
        lines.append("| " + " | ".join(str(row[c]) for c in columns) + " |")
    lines += [
        "",
        "Not in the table: PEGASOS QKA (B6/E9) — EVIDENCE_MISSING, paper underspecified (F3); "
        "GNN baseline — EVIDENCE_MISSING, BRACS features unavailable (F1); B7 classical "
        "sub-sampled alignment — not run (optional in the Phase 1 plan).",
    ]
    (RESULTS_DIR / "fair_comparison.md").write_text("\n".join(lines) + "\n")
    outcomes = claim_outcomes(table)
    (RESULTS_DIR / "claim_outcomes.md").write_text("\n".join(outcomes) + "\n")
    print(f"rows={len(table)} runs_checked={total_expected}")
    print("\n".join(outcomes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
