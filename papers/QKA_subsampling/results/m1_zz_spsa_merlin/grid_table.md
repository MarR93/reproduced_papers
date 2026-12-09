# m1_zz_spsa_merlin: COMPLETE SWEEP

Sweep `m1_zz_spsa_merlin_20261109-133614`, 65/65 runs, code bd09765 / ea1d3015d41f. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mesh | full | 1 | trained_at_stop | 5 | 0.765 | 0.105 | 0.677 | 0.069 | 2.575e+06 |  |  |  |  |  |
| mesh | full | 1 | untrained | 5 | 0.761 | 0.104 | 0.685 | 0.072 |  |  | [-0.068, +0.067] | [-0.060, +0.074] | not shown equivalent | inconclusive |
| mesh | full | 1 | feature_map_only | 5 | 0.752 | 0.101 | 0.731 | 0.077 |  |  | [-0.067, +0.043] | [-0.009, +0.117] | not shown equivalent | inconclusive |
| mesh | 32 | 1 | trained_at_stop | 5 | 0.808 | 0.097 | 0.715 | 0.038 | 1.922e+05 | 13.392 | [-0.012, +0.114] | [-0.012, +0.093] | not shown equivalent | inconclusive |
| mesh | 32 | 4 | trained_at_stop | 5 | 0.793 | 0.090 | 0.733 | 0.063 | 1.031e+06 | 2.497 | [-0.014, +0.076] | [+0.005, +0.118] | not shown equivalent | inconclusive |
| mesh | 32 | 8 | trained_at_stop | 5 | 0.800 | 0.079 | 0.727 | 0.017 | 1.688e+06 | 1.525 | [-0.020, +0.092] | [-0.009, +0.124] | not shown equivalent | inconclusive |
| mesh | 16 | 1 | trained_at_stop | 5 | 0.782 | 0.084 | 0.706 | 0.075 | 4.766e+04 | 54.015 | [-0.034, +0.071] | [-0.043, +0.101] | not shown equivalent | inconclusive |
| mesh | 16 | 4 | trained_at_stop | 5 | 0.796 | 0.088 | 0.727 | 0.059 | 2.183e+05 | 11.794 | [-0.027, +0.099] | [-0.008, +0.115] | not shown equivalent | inconclusive |
| mesh | 16 | 8 | trained_at_stop | 5 | 0.788 | 0.089 | 0.722 | 0.039 | 4.689e+05 | 5.491 | [-0.034, +0.090] | [-0.013, +0.113] | not shown equivalent | inconclusive |
| mesh | 8 | 1 | trained_at_stop | 5 | 0.766 | 0.106 | 0.670 | 0.102 | 1.037e+04 | 248.377 | [-0.066, +0.071] | [-0.079, +0.060] | not shown equivalent | inconclusive |
| mesh | 8 | 4 | trained_at_stop | 5 | 0.779 | 0.099 | 0.696 | 0.095 | 3.125e+04 | 82.392 | [-0.043, +0.076] | [-0.056, +0.087] | not shown equivalent | inconclusive |
| mesh | 8 | 8 | trained_at_stop | 5 | 0.783 | 0.089 | 0.696 | 0.059 | 7.594e+04 | 33.905 | [-0.030, +0.072] | [-0.046, +0.083] | not shown equivalent | inconclusive |
| mesh | 4 | 1 | trained_at_stop | 5 | 0.781 | 0.099 | 0.664 | 0.097 | 2650 | 971.685 | [-0.037, +0.078] | [-0.092, +0.057] | not shown equivalent | inconclusive |
| mesh | 4 | 4 | trained_at_stop | 5 | 0.772 | 0.103 | 0.692 | 0.080 | 8582 | 299.983 | [-0.059, +0.077] | [-0.057, +0.085] | not shown equivalent | inconclusive |
| mesh | 4 | 8 | trained_at_stop | 5 | 0.764 | 0.104 | 0.685 | 0.072 | 1.212e+04 | 212.340 | [-0.062, +0.064] | [-0.057, +0.075] | not shown equivalent | inconclusive |
