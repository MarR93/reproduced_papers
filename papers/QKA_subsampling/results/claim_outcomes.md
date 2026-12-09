# Claim outcomes (Phase 5, rules frozen in LOG.md 'Phase 5 Comparison Plan')

> **Superseded in part (post-handoff audit, 2026-12-09).** These outcomes are kept as issued at handoff. Every accuracy here is read at the lowest recorded loss (a hindsight checkpoint), "queries to stop" is a prefix of the executed cost, and B3 inherits both. Accuracy at an equal executed budget is unresolved. 43 of the 48 "equivalent" C1 cells sit at the ROC AUC = 1 ceiling with a zero-width interval. The two PCam configs are one task at two sample sizes. See `README.md`, "Post-Audit Corrections", and `results/post_audit/`.

| Claim | Outcome | Evidence computed by `utils/fair_comparison.py` |
|---|---|---|
| C1 accuracy kept | PARTIALLY_SUPPORTED | E1–E6, k ≥ 8 cells: equivalent 48/108, lower 2/108 (rule: SUPPORTED needs ≥ 50 % equivalent and ≤ 10 % lower) |
| C2 fewer queries | SUPPORTED | E1–E6 cells with sub-kernel ≥ B3 query-matched full kernel: 138/144 (96%, rule ≥ 75 %); median speed-up > 1: 134/144 (93%, rule ≥ 90 %) |
| C3 k, s independent of m | SUPPORTED (substitute) | gate ZZ scaling: full-kernel queries ×194, k = 16 queries vary ×1.75, k = 16 s = 1 at m = 1536: inconclusive; MerLin: ×134 vs ×2.24, inconclusive |
| C6 QKA vs QFK / classical / PEGASOS / GNN | UNRESOLVED | PCam: largest |trained full QKA − B5| or |trained − B4| = 0.017 ROC AUC (tie tolerance 0.02); PEGASOS and GNN EVIDENCE_MISSING |
