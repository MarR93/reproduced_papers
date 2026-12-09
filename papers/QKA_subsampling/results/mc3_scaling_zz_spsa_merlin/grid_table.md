# mc3_scaling_zz_spsa_merlin: COMPLETE SWEEP

Sweep `mc3_scaling_zz_spsa_merlin_20261109-140503`, 75/75 runs, code bd09765 / ea1d3015d41f. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mesh | full | 1 | trained_at_stop | 5 | 0.786 | 0.105 | 0.682 | 0.122 | 3.419e+07 |  |  |  |  |  |
| mesh | full | 1 | untrained | 5 | 0.789 | 0.117 | 0.749 | 0.091 |  |  | [-0.037, +0.042] | [+0.019, +0.133] | not shown equivalent | inconclusive |
| mesh | full | 1 | feature_map_only | 5 | 0.779 | 0.099 | 0.675 | 0.124 |  |  | [-0.057, +0.045] | [-0.072, +0.046] | not shown equivalent | inconclusive |
| mesh | 16 | 1 | trained_at_stop | 5 | 0.790 | 0.114 | 0.723 | 0.100 | 3.946e+04 | 866.642 | [-0.034, +0.043] | [-0.016, +0.109] | not shown equivalent | inconclusive |
| mesh | 16 | 4 | trained_at_stop | 5 | 0.767 | 0.120 | 0.730 | 0.089 | 2.54e+05 | 134.615 | [-0.059, +0.019] | [+0.002, +0.110] | not shown equivalent | inconclusive |
| mesh | full | 1 | trained_at_stop | 5 | 0.881 | 0.070 | 0.780 | 0.083 | 1.32e+08 |  |  |  |  |  |
| mesh | full | 1 | untrained | 5 | 0.850 | 0.045 | 0.806 | 0.064 |  |  | [-0.083, +0.021] | [-0.064, +0.120] | not shown equivalent | inconclusive |
| mesh | full | 1 | feature_map_only | 5 | 0.884 | 0.077 | 0.791 | 0.063 |  |  | [-0.027, +0.033] | [-0.043, +0.067] | not shown equivalent | inconclusive |
| mesh | 16 | 1 | trained_at_stop | 5 | 0.841 | 0.072 | 0.780 | 0.063 | 4.428e+04 | 2981 | [-0.095, -0.002] | [-0.070, +0.068] | not shown equivalent | lower |
| mesh | 16 | 4 | trained_at_stop | 5 | 0.829 | 0.058 | 0.793 | 0.053 | 2.146e+05 | 615.247 | [-0.113, -0.007] | [-0.062, +0.083] | not shown equivalent | lower |
| mesh | full | 1 | trained_at_stop | 5 | 0.765 | 0.105 | 0.677 | 0.069 | 2.575e+06 |  |  |  |  |  |
| mesh | full | 1 | untrained | 5 | 0.761 | 0.104 | 0.685 | 0.072 |  |  | [-0.070, +0.062] | [-0.058, +0.073] | not shown equivalent | inconclusive |
| mesh | full | 1 | feature_map_only | 5 | 0.752 | 0.101 | 0.731 | 0.077 |  |  | [-0.068, +0.042] | [-0.008, +0.114] | not shown equivalent | inconclusive |
| mesh | 16 | 1 | trained_at_stop | 5 | 0.782 | 0.084 | 0.706 | 0.075 | 4.766e+04 | 54.015 | [-0.031, +0.070] | [-0.041, +0.096] | not shown equivalent | inconclusive |
| mesh | 16 | 4 | trained_at_stop | 5 | 0.796 | 0.088 | 0.727 | 0.059 | 2.183e+05 | 11.794 | [-0.029, +0.101] | [-0.010, +0.119] | not shown equivalent | inconclusive |
| mesh | full | 1 | trained_at_stop | 5 | 0.880 | 0.042 | 0.830 | 0.053 | 3.459e+08 |  |  |  |  |  |
| mesh | full | 1 | untrained | 5 | 0.877 | 0.039 | 0.836 | 0.041 |  |  | [-0.034, +0.027] | [-0.032, +0.041] | not shown equivalent | inconclusive |
| mesh | full | 1 | feature_map_only | 5 | 0.876 | 0.063 | 0.810 | 0.063 |  |  | [-0.033, +0.024] | [-0.081, +0.032] | not shown equivalent | inconclusive |
| mesh | 16 | 1 | trained_at_stop | 5 | 0.880 | 0.044 | 0.811 | 0.030 | 2.642e+04 | 1.309e+04 | [-0.020, +0.023] | [-0.054, +0.020] | not shown equivalent | inconclusive |
| mesh | 16 | 4 | trained_at_stop | 5 | 0.881 | 0.039 | 0.823 | 0.036 | 2.12e+05 | 1632 | [-0.025, +0.026] | [-0.052, +0.034] | not shown equivalent | inconclusive |
| mesh | full | 1 | trained_at_stop | 5 | 0.848 | 0.083 | 0.799 | 0.058 | 9.098e+06 |  |  |  |  |  |
| mesh | full | 1 | untrained | 5 | 0.844 | 0.076 | 0.751 | 0.121 |  |  | [-0.052, +0.041] | [-0.130, +0.026] | not shown equivalent | inconclusive |
| mesh | full | 1 | feature_map_only | 5 | 0.834 | 0.061 | 0.753 | 0.072 |  |  | [-0.066, +0.039] | [-0.107, +0.014] | not shown equivalent | inconclusive |
| mesh | 16 | 1 | trained_at_stop | 5 | 0.857 | 0.082 | 0.748 | 0.086 | 5.141e+04 | 176.983 | [-0.034, +0.052] | [-0.121, +0.008] | not shown equivalent | inconclusive |
| mesh | 16 | 4 | trained_at_stop | 5 | 0.863 | 0.078 | 0.772 | 0.089 | 1.135e+05 | 80.181 | [-0.033, +0.063] | [-0.088, +0.033] | not shown equivalent | inconclusive |
