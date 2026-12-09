# m2_zz_adam_merlin: COMPLETE SWEEP

Sweep `m2_zz_adam_merlin_20261109-133614`, 65/65 runs, code bd09765 / ea1d3015d41f. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mesh | full | 1 | trained_at_stop | 5 | 0.764 | 0.119 | 0.704 | 0.050 | 3.26e+06 |  |  |  |  |  |
| mesh | full | 1 | untrained | 5 | 0.761 | 0.104 | 0.685 | 0.072 |  |  | [-0.023, +0.025] | [-0.057, +0.012] | not shown equivalent | inconclusive |
| mesh | full | 1 | feature_map_only | 5 | 0.752 | 0.101 | 0.731 | 0.077 |  |  | [-0.079, +0.056] | [-0.042, +0.090] | not shown equivalent | inconclusive |
| mesh | 32 | 1 | trained_at_stop | 5 | 0.759 | 0.110 | 0.703 | 0.047 | 8.292e+05 | 3.932 | [-0.033, +0.027] | [-0.041, +0.038] | not shown equivalent | inconclusive |
| mesh | 32 | 4 | trained_at_stop | 5 | 0.774 | 0.099 | 0.690 | 0.092 | 3.281e+06 | 0.994 | [-0.021, +0.049] | [-0.071, +0.036] | not shown equivalent | inconclusive |
| mesh | 32 | 8 | trained_at_stop | 5 | 0.758 | 0.105 | 0.678 | 0.073 | 6.004e+06 | 0.543 | [-0.042, +0.025] | [-0.061, +0.000] | not shown equivalent | inconclusive |
| mesh | 16 | 1 | trained_at_stop | 5 | 0.776 | 0.105 | 0.677 | 0.087 | 2.122e+05 | 15.368 | [-0.018, +0.046] | [-0.085, +0.013] | not shown equivalent | inconclusive |
| mesh | 16 | 4 | trained_at_stop | 5 | 0.763 | 0.114 | 0.697 | 0.045 | 8.212e+05 | 3.970 | [-0.029, +0.027] | [-0.038, +0.024] | not shown equivalent | inconclusive |
| mesh | 16 | 8 | trained_at_stop | 5 | 0.763 | 0.110 | 0.710 | 0.065 | 1.51e+06 | 2.159 | [-0.024, +0.024] | [-0.031, +0.042] | not shown equivalent | inconclusive |
| mesh | 8 | 1 | trained_at_stop | 5 | 0.762 | 0.113 | 0.672 | 0.104 | 4.63e+04 | 70.418 | [-0.041, +0.037] | [-0.094, +0.018] | not shown equivalent | inconclusive |
| mesh | 8 | 4 | trained_at_stop | 5 | 0.778 | 0.120 | 0.684 | 0.087 | 1.374e+05 | 23.721 | [-0.018, +0.049] | [-0.068, +0.018] | not shown equivalent | inconclusive |
| mesh | 8 | 8 | trained_at_stop | 5 | 0.789 | 0.095 | 0.691 | 0.066 | 4.176e+05 | 7.808 | [-0.005, +0.062] | [-0.051, +0.014] | not shown equivalent | inconclusive |
| mesh | 4 | 1 | trained_at_stop | 5 | 0.793 | 0.121 | 0.696 | 0.099 | 9454 | 344.884 | [-0.009, +0.069] | [-0.076, +0.051] | not shown equivalent | inconclusive |
| mesh | 4 | 4 | trained_at_stop | 5 | 0.784 | 0.108 | 0.681 | 0.113 | 2.527e+04 | 129.012 | [-0.013, +0.055] | [-0.099, +0.027] | not shown equivalent | inconclusive |
| mesh | 4 | 8 | trained_at_stop | 5 | 0.787 | 0.102 | 0.703 | 0.064 | 8.424e+04 | 38.704 | [-0.019, +0.066] | [-0.053, +0.054] | not shown equivalent | inconclusive |
