"""Cross-modality comparison of the Phase 4 MerLin grids with the Phase 3 gate grids.

Applies the criteria predeclared in LOG.md "Phase 4 Adaptation Plan" to each
pair of grid tables written by ``utils/aggregate_grid.py``:

1. photonic full-kernel mean test ROC AUC within +/-0.05 of the gate
   full-kernel mean (average of the HE and RA full-kernel means);
2. the fraction of k >= 8 sub-kernel cells whose paired ROC AUC CI lies
   entirely below zero ("lower") differs from the gate fraction (HE and RA
   pooled) by at most 0.25;
3. every photonic sub-kernel cell has a paired median speed-up > 1.

A pair meeting 2 and 3 but not 1 is reported as "sub-sampling behaviour
preserved, absolute accuracy differs". Equivalence counts (predeclared
+/-0.02 ROC AUC / +/-0.05 F1 rule) and the controls are reported alongside.

Writes ``results/merlin_vs_gate.csv`` and ``results/merlin_vs_gate.md``.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/compare_merlin_with_gate.py
"""

from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import PAPER_DIR  # noqa: E402

RESULTS_DIR = PAPER_DIR / "results"
FULL_KERNEL_TOLERANCE = 0.05
LOWER_FRACTION_TOLERANCE = 0.25
MIN_SUBKERNEL_SIZE = 8

SWEEP_PAIRS = (
    ("m1_zz_spsa_merlin", "e1_zz_spsa"),
    ("m2_zz_adam_merlin", "e2_zz_adam"),
    ("m3_zz_gd_merlin", "e3_zz_gd"),
    ("m4_coset_spsa_merlin", "e4_coset_spsa"),
    ("m5_coset_adam_merlin", "e5_coset_adam"),
    ("m6_coset_gd_merlin", "e6_coset_gd"),
    ("m7_bracs_af_vs_d_spsa_pcam_merlin", "e7_bracs_af_vs_d_spsa_pcam"),
    ("m8_bracs_nbu_vs_afd_spsa_pcam_merlin", "e8_bracs_nbu_vs_afd_spsa_pcam"),
)


def read_grid(sweep_name: str) -> list[dict]:
    path = RESULTS_DIR / sweep_name / "grid_table.csv"
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    incomplete = [r for r in rows if r["status"] != "COMPLETE"]
    if incomplete:
        raise ValueError(f"{path} has {len(incomplete)} incomplete rows")
    return rows


def summarize(rows: list[dict]) -> dict:
    trained = [r for r in rows if r["arm"] == "trained_at_stop"]
    full = [r for r in trained if r["k"] == "full"]
    subs = [r for r in trained if r["k"] != "full"]
    large = [r for r in subs if int(r["k"]) >= MIN_SUBKERNEL_SIZE]

    def control(arm: str) -> float:
        return statistics.mean(
            float(r["roc_auc_mean"]) for r in rows if r["arm"] == arm
        )

    return {
        "ansatze": sorted({r["ansatz"] for r in trained}),
        "full_roc_auc": statistics.mean(float(r["roc_auc_mean"]) for r in full),
        "full_roc_auc_std": statistics.mean(float(r["roc_auc_std"]) for r in full),
        "sub_roc_auc_min": min(float(r["roc_auc_mean"]) for r in subs),
        "sub_roc_auc_max": max(float(r["roc_auc_mean"]) for r in subs),
        "cells": len(subs),
        "equivalent": sum(r["verdict_vs_full"] == "equivalent" for r in subs),
        "lower_all": sum(r["direction_roc_auc"] == "lower" for r in subs),
        "large_cells": len(large),
        "lower_fraction_large": sum(r["direction_roc_auc"] == "lower" for r in large)
        / len(large),
        "min_speedup": min(float(r["speedup_median_paired"]) for r in subs),
        "max_speedup": max(float(r["speedup_median_paired"]) for r in subs),
        "untrained_roc_auc": control("untrained"),
        "feature_map_only_roc_auc": control("feature_map_only"),
    }


def compare(merlin_name: str, gate_name: str) -> dict:
    merlin = summarize(read_grid(merlin_name))
    gate = summarize(read_grid(gate_name))
    criterion_full = (
        abs(merlin["full_roc_auc"] - gate["full_roc_auc"]) <= FULL_KERNEL_TOLERANCE
    )
    criterion_lower = (
        abs(merlin["lower_fraction_large"] - gate["lower_fraction_large"])
        <= LOWER_FRACTION_TOLERANCE
    )
    criterion_speedup = merlin["min_speedup"] > 1.0
    if criterion_full and criterion_lower and criterion_speedup:
        outcome = "preserved"
    elif criterion_lower and criterion_speedup:
        outcome = "sub-sampling behaviour preserved, absolute accuracy differs"
    else:
        outcome = "not preserved"
    return {
        "merlin_sweep": merlin_name,
        "gate_sweep": gate_name,
        "merlin_full_roc_auc": round(merlin["full_roc_auc"], 4),
        "gate_full_roc_auc": round(gate["full_roc_auc"], 4),
        "criterion_1_full_within_0.05": criterion_full,
        "merlin_lower_fraction_k_ge_8": round(merlin["lower_fraction_large"], 3),
        "gate_lower_fraction_k_ge_8": round(gate["lower_fraction_large"], 3),
        "criterion_2_lower_fraction_within_0.25": criterion_lower,
        "merlin_min_speedup": round(merlin["min_speedup"], 2),
        "merlin_max_speedup": round(merlin["max_speedup"], 2),
        "gate_min_speedup": round(gate["min_speedup"], 2),
        "gate_max_speedup": round(gate["max_speedup"], 2),
        "criterion_3_all_speedups_above_1": criterion_speedup,
        "outcome": outcome,
        "merlin_equivalent": f"{merlin['equivalent']}/{merlin['cells']}",
        "gate_equivalent": f"{gate['equivalent']}/{gate['cells']}",
        "merlin_lower_all_k": f"{merlin['lower_all']}/{merlin['cells']}",
        "gate_lower_all_k": f"{gate['lower_all']}/{gate['cells']}",
        "merlin_sub_roc_auc_range": f"{merlin['sub_roc_auc_min']:.3f}–"
        f"{merlin['sub_roc_auc_max']:.3f}",
        "gate_sub_roc_auc_range": f"{gate['sub_roc_auc_min']:.3f}–"
        f"{gate['sub_roc_auc_max']:.3f}",
        "merlin_untrained_roc_auc": round(merlin["untrained_roc_auc"], 3),
        "gate_untrained_roc_auc": round(gate["untrained_roc_auc"], 3),
        "merlin_feature_map_only_roc_auc": round(merlin["feature_map_only_roc_auc"], 3),
        "gate_feature_map_only_roc_auc": round(gate["feature_map_only_roc_auc"], 3),
    }


def main() -> int:
    rows = [compare(merlin, gate) for merlin, gate in SWEEP_PAIRS]
    with (RESULTS_DIR / "merlin_vs_gate.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# MerLin adaptation vs gate-based reproduction (test ROC AUC, 5 seeds)",
        "",
        "Criteria predeclared in LOG.md 'Phase 4 Adaptation Plan': (1) photonic"
        " full kernel within ±0.05 of the gate full kernel (HE/RA mean); (2)"
        " fraction of k ≥ 8 cells with ROC AUC CI below 0 within ±0.25 of the gate"
        " fraction; (3) all photonic sub-kernel paired median speed-ups > 1."
        " Gate rows pool HE and RA; photonic rows use the single mesh ansatz.",
        "",
        "| MerLin sweep | full ROC AUC (MerLin / gate) | (1) | lower frac. k≥8"
        " (MerLin / gate) | (2) | speed-up range (MerLin / gate) | (3) |"
        " equivalent (MerLin / gate) | untrained (MerLin / gate) |"
        " feature map only (MerLin / gate) | outcome |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['merlin_sweep']} | {r['merlin_full_roc_auc']:.3f} / "
            f"{r['gate_full_roc_auc']:.3f} | "
            f"{'yes' if r['criterion_1_full_within_0.05'] else 'no'} | "
            f"{r['merlin_lower_fraction_k_ge_8']:.2f} / "
            f"{r['gate_lower_fraction_k_ge_8']:.2f} | "
            f"{'yes' if r['criterion_2_lower_fraction_within_0.25'] else 'no'} | "
            f"{r['merlin_min_speedup']:.1f}–{r['merlin_max_speedup']:.1f} / "
            f"{r['gate_min_speedup']:.1f}–{r['gate_max_speedup']:.1f} | "
            f"{'yes' if r['criterion_3_all_speedups_above_1'] else 'no'} | "
            f"{r['merlin_equivalent']} / {r['gate_equivalent']} | "
            f"{r['merlin_untrained_roc_auc']:.3f} / {r['gate_untrained_roc_auc']:.3f} | "
            f"{r['merlin_feature_map_only_roc_auc']:.3f} / "
            f"{r['gate_feature_map_only_roc_auc']:.3f} | {r['outcome']} |"
        )
    (RESULTS_DIR / "merlin_vs_gate.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
