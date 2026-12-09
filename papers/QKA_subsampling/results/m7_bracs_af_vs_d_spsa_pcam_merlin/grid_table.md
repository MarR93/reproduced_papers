# m7_bracs_af_vs_d_spsa_pcam_merlin: COMPLETE SWEEP

Sweep `m7_bracs_af_vs_d_spsa_pcam_merlin_20261109-141738`, 25/25 runs, code bd09765 / ea1d3015d41f. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mesh | full | 1 | trained_at_stop | 5 | 0.826 | 0.015 | 0.759 | 0.024 | 6.227e+08 |  |  |  |  |  |
| mesh | full | 1 | untrained | 5 | 0.823 | 0.016 | 0.754 | 0.021 |  |  | [-0.011, +0.003] | [-0.019, +0.008] | equivalent | inconclusive |
| mesh | full | 1 | feature_map_only | 5 | 0.819 | 0.018 | 0.743 | 0.025 |  |  | [-0.024, +0.004] | [-0.044, +0.007] | not shown equivalent | inconclusive |
| mesh | 16 | 1 | trained_at_stop | 5 | 0.821 | 0.017 | 0.746 | 0.020 | 7.603e+04 | 8191 | [-0.021, +0.006] | [-0.044, +0.008] | not shown equivalent | inconclusive |
| mesh | 16 | 4 | trained_at_stop | 5 | 0.826 | 0.015 | 0.758 | 0.017 | 3.073e+05 | 2027 | [-0.008, +0.009] | [-0.017, +0.013] | equivalent | inconclusive |
| mesh | 8 | 1 | trained_at_stop | 5 | 0.823 | 0.016 | 0.753 | 0.022 | 2.008e+04 | 3.102e+04 | [-0.011, +0.005] | [-0.018, +0.005] | equivalent | inconclusive |
| mesh | 8 | 4 | trained_at_stop | 5 | 0.817 | 0.015 | 0.740 | 0.021 | 7.459e+04 | 8349 | [-0.028, +0.002] | [-0.057, +0.004] | not shown equivalent | inconclusive |
