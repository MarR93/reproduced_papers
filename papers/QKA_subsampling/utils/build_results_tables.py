"""Phase 6 results tables: every reproduced paper item against the paper.

Reads structured artifacts only:

- ``results/<sweep>/paper_comparison.csv`` (``utils/compare_with_paper.py``) for
  the gate grids E1-E8;
- ``results/statistics_summary.csv`` (``utils/summarize_statistics.py``) for
  the classical B5 baseline;
- ``results/c3_scaling_zz_spsa/grid_table.csv`` for the m-scaling study;
- ``results/merlin_vs_gate.csv`` and ``results/merlin_hardware_report.csv``
  for the MerLin adaptation;
- ``results/claim_outcomes.md`` is not parsed; the claim-support column uses
  the Phase 5 outcomes recorded there (see ``CLAIM_SUPPORT``).

Agreement rules (documentation rules, applied identically to every row):

- metric agreement per cell: |paper - reproduced mean| <= max(2 std, 0.02)
  ROC AUC. A row reports the agreeing cells out of all cells (full kernel plus
  sub-kernels) and is labelled ``yes`` (>= 75 %), ``partial`` (>= 25 %) or
  ``no``;
- trend agreement: Spearman rank correlation between the paper's and our
  per-cell speed-ups over the sub-kernel cells; ``yes`` if rho >= 0.7,
  ``partial`` if rho >= 0.4, else ``no``.

Writes ``results/results_tables.md`` and ``results/results_tables.csv``.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/build_results_tables.py
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_style import PAPER_DIR  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

RESULTS_DIR = PAPER_DIR / "results"
METRIC_TOLERANCE = 0.02

# (sweep, paper item, scope label)
GATE_GRIDS = (
    ("e1_zz_spsa", "T-III / Fig. 2 upper (ZZ, SPSA)", "paper-accurate"),
    ("e2_zz_adam", "T-IV (ZZ, ADAM)", "paper-accurate"),
    ("e3_zz_gd", "T-V (ZZ, GD)", "paper-accurate"),
    ("e4_coset_spsa", "T-VI / Fig. 2 lower (Coset, SPSA)", "paper-accurate"),
    ("e5_coset_adam", "T-VII (Coset, ADAM)", "paper-accurate"),
    ("e6_coset_gd", "T-VIII (Coset, GD)", "paper-accurate"),
    (
        "e7_bracs_af_vs_d_spsa_pcam",
        "T-X / Fig. 3 left (AF vs D, SPSA)",
        "substitute-data",
    ),
    (
        "e7_bracs_af_vs_d_adam_pcam_reduced",
        "T-X (AF vs D, ADAM)",
        "substitute-data, partial",
    ),
    (
        "e7_bracs_af_vs_d_gd_pcam_reduced",
        "T-X (AF vs D, GD)",
        "substitute-data, partial",
    ),
    (
        "e8_bracs_nbu_vs_afd_spsa_pcam",
        "T-XII / Fig. 3 right (NBU vs AFD, SPSA)",
        "substitute-data",
    ),
    (
        "e8_bracs_nbu_vs_afd_adam_pcam_reduced",
        "T-XII (NBU vs AFD, ADAM)",
        "substitute-data, partial",
    ),
    (
        "e8_bracs_nbu_vs_afd_gd_pcam_reduced",
        "T-XII (NBU vs AFD, GD)",
        "substitute-data, partial",
    ),
)

# Phase 5 claim outcomes (results/claim_outcomes.md, rules frozen in LOG.md).
CLAIM_SUPPORT = {
    "C1": "partially supported",
    "C2": "supported",
    "C3": "supported (substitute)",
    "C4": "partially supported",
    "C5": "partially supported",
    "C6": "unresolved",
    "C7": "not tested",
}

# Paper reference rows T-IX / T-XI: best classical kernel SVC test ROC AUC.
PAPER_CLASSICAL = {
    "bracs_af_vs_d": ("T-IX (AF vs D references)", 0.802),
    "bracs_nbu_vs_afd": ("T-XI (NBU vs AFD references)", 0.859),
}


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


def label(fraction: float, high: float, low: float) -> str:
    if fraction >= high:
        return "yes"
    if fraction >= low:
        return "partial"
    return "no"


def gate_rows() -> list[dict]:
    rows = []
    for sweep, item, scope in GATE_GRIDS:
        cells = read_csv(RESULTS_DIR / sweep / "paper_comparison.csv")
        for ansatz in ("HE", "RA"):
            mine = [c for c in cells if c["ansatz"] == ansatz]
            full = next(c for c in mine if c["k"] == "full")
            subs = [c for c in mine if c["k"] != "full"]
            agreeing = sum(
                abs(float(c["paper_roc_auc"]) - float(c["roc_auc_mean"]))
                <= max(2 * float(c["roc_auc_std"]), METRIC_TOLERANCE)
                for c in mine
            )
            rho = spearmanr(
                [float(c["paper_speedup"]) for c in subs],
                [float(c["speedup"]) for c in subs],
            ).statistic
            paper_full = float(full["paper_roc_auc"])
            ours_full = float(full["roc_auc_mean"])
            sub_ours = [float(c["roc_auc_mean"]) for c in subs]
            sub_paper = [float(c["paper_roc_auc"]) for c in subs]
            speed_ours = [float(c["speedup"]) for c in subs]
            speed_paper = [float(c["paper_speedup"]) for c in subs]
            comment = (
                f"sub-kernel ROC AUC {min(sub_ours):.3f}–{max(sub_ours):.3f} "
                f"(paper {min(sub_paper):.3f}–{max(sub_paper):.3f}); "
                f"mean-ratio speed-up {min(speed_ours):.1f}–{max(speed_ours):.1f} "
                f"(paper {min(speed_paper):.1f}–{max(speed_paper):.1f})"
            )
            if "substitute" in scope:
                comment += "; PCam substitutes BRACS, absolute values not comparable"
            rows.append(
                {
                    "paper_item": f"{item}, {ansatz}",
                    "claims_tested": "C1, C2, C5",
                    "paper_value": f"full {paper_full:.3f}",
                    "reproduced_value": f"full {ours_full:.3f} ± "
                    f"{float(full['roc_auc_std']):.3f}",
                    "delta": f"{ours_full - paper_full:+.3f}",
                    "metric_agreement": f"{label(agreeing / len(mine), 0.75, 0.25)} "
                    f"({agreeing}/{len(mine)} cells)",
                    "trend_agreement": f"{label(rho, 0.7, 0.4) if not math.isnan(rho) else 'n/a'}"
                    f" (speed-up ρ = {rho:.2f})",
                    "claim_support": f"C1 {CLAIM_SUPPORT['C1']}; C2 {CLAIM_SUPPORT['C2']}",
                    "seeds": full["seeds"],
                    "scope": scope,
                    "comment": comment,
                }
            )
    return rows


def classical_rows() -> list[dict]:
    rows = []
    summary = read_csv(RESULTS_DIR / "statistics_summary.csv")
    for row in summary:
        key = row["dataset"]
        if key not in PAPER_CLASSICAL or row["ansatz"] != "HE":
            continue
        if row["optimizer"] != "SPSA":
            continue
        item, paper_value = PAPER_CLASSICAL[key]
        ours = float(row["classical_b5_roc_auc"].split(" ")[0])
        trained = float(row["full_roc_auc"].split(" ")[0])
        seeds = row["classical_b5_roc_auc"].split("; ")[1].split(" ")[0]
        rows.append(
            {
                "paper_item": f"{item}, best classical kernel",
                "claims_tested": "C6",
                "paper_value": f"{paper_value:.3f}",
                "reproduced_value": row["classical_b5_roc_auc"],
                "delta": f"{ours - paper_value:+.3f}",
                "metric_agreement": "not comparable (different data)",
                "trend_agreement": (
                    "tie with trained HE QKA"
                    if abs(ours - trained) <= METRIC_TOLERANCE
                    else "separated from trained HE QKA"
                )
                + f" ({row['full_roc_auc']})",
                "claim_support": f"C6 {CLAIM_SUPPORT['C6']}",
                "seeds": seeds,
                "scope": "substitute-data",
                "comment": "GNN row and PEGASOS QKA (T-I) not run",
            }
        )
    return rows


def scaling_row() -> dict:
    cells = read_csv(RESULTS_DIR / "c3_scaling_zz_spsa" / "grid_table.csv")
    trained = [
        c for c in cells if c["arm"] == "trained_at_stop" and c["ansatz"] == "HE"
    ]

    def queries(k: str, s: str) -> dict[int, float]:
        return {
            int(c["m"]): float(c["queries_to_stop_mean"])
            for c in trained
            if c["k"] == k and c["s"] == s
        }

    full = queries("full", "1")
    sub = queries("16", "1")
    m_low, m_high = min(full), max(full)
    largest = {c["k"]: c for c in trained if int(c["m"]) == m_high and c["s"] == "1"}
    return {
        "paper_item": "T-X / T-XII k = 16, s = 1 at m = 1566, 2796 (C3 evidence)",
        "claims_tested": "C3",
        "paper_value": "k, s fixed while m grows ×1.8",
        "reproduced_value": f"ZZ m = {m_low} → {m_high}: full-kernel queries "
        f"×{full[m_high] / full[m_low]:.0f}, k = 16 queries ×{sub[m_high] / sub[m_low]:.2f}"
        f" (endpoints; ×{max(sub.values()) / min(sub.values()):.2f} max/min over all m)",
        "delta": "—",
        "metric_agreement": f"ROC AUC at m = {m_high}: full {float(largest['full']['roc_auc_mean']):.3f}, "
        f"k = 16 {float(largest['16']['roc_auc_mean']):.3f}",
        "trend_agreement": "yes (sub-kernel cost flat in m)",
        "claim_support": f"C3 {CLAIM_SUPPORT['C3']}",
        "seeds": trained[0]["completed_runs"],
        "scope": "synthetic scaling substitute",
        "comment": "HE ansatz shown; BRACS evidence itself not testable",
    }


def fixed_rows() -> list[dict]:
    return [
        {
            "paper_item": "App. D Figs. 4–7 (loss curves)",
            "claims_tested": "C4",
            "paper_value": "sub-kernels converge more slowly",
            "reproduced_value": "results/e[1-6]_*/loss_curves.png",
            "delta": "—",
            "metric_agreement": "qualitative",
            "trend_agreement": "partial: yes for SPSA/ADAM on ZZ/Coset, no for GD and PCam",
            "claim_support": f"C4 {CLAIM_SUPPORT['C4']}",
            "seeds": "5",
            "scope": "paper-accurate",
            "comment": "min-max normalisation as in the paper",
        },
        {
            "paper_item": "App. B T-I (PEGASOS QKA)",
            "claims_tested": "C6",
            "paper_value": "F1 0.766 / 0.787",
            "reproduced_value": "not run",
            "delta": "—",
            "metric_agreement": "—",
            "trend_agreement": "—",
            "claim_support": f"C6 {CLAIM_SUPPORT['C6']}",
            "seeds": "0",
            "scope": "not reproduced",
            "comment": "θ schedule not given in the paper",
        },
        {
            "paper_item": "App. C T-II (ibm_nairobi)",
            "claims_tested": "C7",
            "paper_value": "full 0.85 vs k = 4 s = 8 0.992",
            "reproduced_value": "not run",
            "delta": "—",
            "metric_agreement": "—",
            "trend_agreement": "—",
            "claim_support": f"C7 {CLAIM_SUPPORT['C7']}",
            "seeds": "0",
            "scope": "not reproduced",
            "comment": "device retired",
        },
    ]


def merlin_rows() -> list[dict]:
    hardware = {
        r["sweep"]: r for r in read_csv(RESULTS_DIR / "merlin_hardware_report.csv")
    }
    rows = []
    for r in read_csv(RESULTS_DIR / "merlin_vs_gate.csv"):
        hw = hardware[r["merlin_sweep"].removesuffix("_merlin")]
        rows.append(
            {
                "merlin_sweep": r["merlin_sweep"],
                "modes": hw["modes"],
                "photons": hw["photons"],
                "input_state": hw["input_state"],
                "fock_dim": hw["fock_dim"],
                "mesh_params": hw["params"],
                "detector": "threshold, ideal",
                "loss_shots": "lossless, analytic",
                "merlin_full_roc_auc": r["merlin_full_roc_auc"],
                "gate_full_roc_auc": r["gate_full_roc_auc"],
                "delta": f"{float(r['merlin_full_roc_auc']) - float(r['gate_full_roc_auc']):+.3f}",
                "equivalent_merlin_gate": f"{r['merlin_equivalent']} / {r['gate_equivalent']}",
                "speedup_merlin": f"{r['merlin_min_speedup']}–{r['merlin_max_speedup']}",
                "untrained_merlin_gate": f"{r['merlin_untrained_roc_auc']} / {r['gate_untrained_roc_auc']}",
                "median_wall_full_s": hw["full_run_s"],
                "median_wall_sub_s": hw["sub_run_s"],
                "outcome": r["outcome"],
            }
        )
    return rows


def to_markdown(rows: list[dict]) -> list[str]:
    header = list(rows[0])
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(r[h]) for h in header) + " |" for r in rows]
    return lines


def main() -> int:
    paper_rows = gate_rows() + classical_rows() + [scaling_row()] + fixed_rows()
    photonic_rows = merlin_rows()
    with (RESULTS_DIR / "results_tables.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paper_rows[0]))
        writer.writeheader()
        writer.writerows(paper_rows)
    lines = [
        "# Results tables (Phase 6)",
        "",
        POST_AUDIT_NOTE,
        "",
        "Test ROC AUC (`predict_proba`) at the lowest-loss stopping point, mean ± std"
        " over seeds; paper values are single runs. Metric agreement per cell:"
        f" |paper − ours| ≤ max(2 std, {METRIC_TOLERANCE}); a row is `yes` at ≥ 75 %"
        " of cells, `partial` at ≥ 25 %. Trend agreement: Spearman ρ of per-cell"
        " speed-ups (paper vs ours) over sub-kernel cells; `yes` at ρ ≥ 0.7,"
        " `partial` at ρ ≥ 0.4. Speed-ups use s·k(k−1)/2 queries per evaluation;"
        " the paper's convention is undefined, so only ratios are compared."
        " Claim support is the Phase 5 outcome (`results/claim_outcomes.md`).",
        "",
        "## Paper items",
        "",
        *to_markdown(paper_rows),
        "",
        "## MerLin adaptation (simulation, hardware-aware fields)",
        "",
        "Gate values pool HE and RA. All MerLin grids: 5 seeds, `MerLin adaptation`"
        " label, not hardware-validated. Criteria in `results/merlin_vs_gate.md`.",
        "",
        *to_markdown(photonic_rows),
        "",
    ]
    (RESULTS_DIR / "results_tables.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
