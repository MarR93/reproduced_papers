# m3_zz_gd_merlin: COMPLETE SWEEP

Sweep `m3_zz_gd_merlin_20261109-133614`, 65/65 runs, code bd09765 / ea1d3015d41f. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mesh | full | 1 | trained_at_stop | 5 | 0.766 | 0.109 | 0.686 | 0.073 | 1.277e+07 |  |  |  |  |  |
| mesh | full | 1 | untrained | 5 | 0.761 | 0.104 | 0.685 | 0.072 |  |  | [-0.073, +0.070] | [-0.071, +0.068] | not shown equivalent | inconclusive |
| mesh | full | 1 | feature_map_only | 5 | 0.752 | 0.101 | 0.731 | 0.077 |  |  | [-0.065, +0.040] | [-0.019, +0.107] | not shown equivalent | inconclusive |
| mesh | 32 | 1 | trained_at_stop | 5 | 0.788 | 0.066 | 0.727 | 0.046 | 1.036e+06 | 12.324 | [-0.037, +0.081] | [-0.013, +0.101] | not shown equivalent | inconclusive |
| mesh | 32 | 4 | trained_at_stop | 5 | 0.787 | 0.056 | 0.715 | 0.061 | 5.066e+06 | 2.520 | [-0.051, +0.091] | [-0.026, +0.086] | not shown equivalent | inconclusive |
| mesh | 32 | 8 | trained_at_stop | 5 | 0.793 | 0.063 | 0.733 | 0.063 | 8.799e+06 | 1.451 | [-0.043, +0.093] | [-0.013, +0.103] | not shown equivalent | inconclusive |
| mesh | 16 | 1 | trained_at_stop | 5 | 0.795 | 0.104 | 0.715 | 0.073 | 2.708e+05 | 47.146 | [-0.035, +0.105] | [-0.038, +0.093] | not shown equivalent | inconclusive |
| mesh | 16 | 4 | trained_at_stop | 5 | 0.791 | 0.091 | 0.721 | 0.077 | 1.051e+06 | 12.148 | [-0.043, +0.098] | [-0.031, +0.101] | not shown equivalent | inconclusive |
| mesh | 16 | 8 | trained_at_stop | 5 | 0.792 | 0.094 | 0.714 | 0.072 | 2.188e+06 | 5.835 | [-0.048, +0.102] | [-0.038, +0.090] | not shown equivalent | inconclusive |
| mesh | 8 | 1 | trained_at_stop | 5 | 0.783 | 0.111 | 0.683 | 0.099 | 4.986e+04 | 256.065 | [-0.061, +0.105] | [-0.081, +0.075] | not shown equivalent | inconclusive |
| mesh | 8 | 4 | trained_at_stop | 5 | 0.784 | 0.097 | 0.710 | 0.067 | 1.722e+05 | 74.161 | [-0.048, +0.088] | [-0.036, +0.089] | not shown equivalent | inconclusive |
| mesh | 8 | 8 | trained_at_stop | 5 | 0.783 | 0.093 | 0.696 | 0.060 | 4.422e+05 | 28.875 | [-0.048, +0.081] | [-0.052, +0.074] | not shown equivalent | inconclusive |
| mesh | 4 | 1 | trained_at_stop | 5 | 0.769 | 0.098 | 0.685 | 0.072 | 1.236e+04 | 1033 | [-0.061, +0.072] | [-0.071, +0.074] | not shown equivalent | inconclusive |
| mesh | 4 | 4 | trained_at_stop | 5 | 0.770 | 0.100 | 0.685 | 0.072 | 4.012e+04 | 318.258 | [-0.059, +0.075] | [-0.076, +0.069] | not shown equivalent | inconclusive |
| mesh | 4 | 8 | trained_at_stop | 5 | 0.763 | 0.105 | 0.678 | 0.073 | 5.658e+04 | 225.653 | [-0.068, +0.072] | [-0.079, +0.066] | not shown equivalent | inconclusive |
