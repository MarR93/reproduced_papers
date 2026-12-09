# m8_bracs_nbu_vs_afd_spsa_pcam_merlin: COMPLETE SWEEP

Sweep `m8_bracs_nbu_vs_afd_spsa_pcam_merlin_20261109-160159`, 25/25 runs, code bd09765 / ea1d3015d41f. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mesh | full | 1 | trained_at_stop | 5 | 0.840 | 0.019 | 0.765 | 0.020 | 1.121e+09 |  |  |  |  |  |
| mesh | full | 1 | untrained | 5 | 0.837 | 0.017 | 0.758 | 0.012 |  |  | [-0.010, +0.003] | [-0.017, +0.006] | equivalent | inconclusive |
| mesh | full | 1 | feature_map_only | 5 | 0.829 | 0.030 | 0.746 | 0.034 |  |  | [-0.024, -0.001] | [-0.035, -0.003] | not shown equivalent | lower |
| mesh | 16 | 1 | trained_at_stop | 5 | 0.834 | 0.029 | 0.758 | 0.031 | 8.402e+04 | 1.334e+04 | [-0.018, +0.002] | [-0.022, +0.006] | equivalent | inconclusive |
| mesh | 16 | 4 | trained_at_stop | 5 | 0.840 | 0.017 | 0.765 | 0.013 | 3.684e+05 | 3042 | [-0.007, +0.006] | [-0.010, +0.011] | equivalent | inconclusive |
| mesh | 8 | 1 | trained_at_stop | 5 | 0.838 | 0.018 | 0.760 | 0.012 | 1.693e+04 | 6.618e+04 | [-0.009, +0.004] | [-0.016, +0.008] | equivalent | inconclusive |
| mesh | 8 | 4 | trained_at_stop | 5 | 0.838 | 0.018 | 0.759 | 0.015 | 4.059e+04 | 2.761e+04 | [-0.009, +0.004] | [-0.016, +0.004] | equivalent | inconclusive |
