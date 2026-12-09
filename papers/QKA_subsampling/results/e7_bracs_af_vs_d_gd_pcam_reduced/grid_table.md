# e7_bracs_af_vs_d_gd_pcam_reduced: COMPLETE SWEEP

Sweep `e7_bracs_af_vs_d_gd_pcam_reduced_20261106-101545`, 30/30 runs, code bd09765 / 173b01dd09cc. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | trained_at_stop | 3 | 0.836 | 0.003 | 0.759 | 0.026 | 4.019e+10 |  |  |  |  |  |
| HE | full | 1 | untrained | 3 | 0.823 | 0.011 | 0.729 | 0.028 |  |  | [-0.029, +0.004] | [-0.049, -0.011] | not shown equivalent | inconclusive |
| HE | full | 1 | feature_map_only | 3 | 0.833 | 0.011 | 0.768 | 0.026 |  |  | [-0.018, +0.013] | [-0.014, +0.031] | equivalent | inconclusive |
| HE | 16 | 1 | trained_at_stop | 3 | 0.821 | 0.015 | 0.724 | 0.027 | 1.289e+06 | 3.118e+04 | [-0.034, +0.002] | [-0.060, -0.012] | not shown equivalent | inconclusive |
| HE | 16 | 4 | trained_at_stop | 3 | 0.820 | 0.014 | 0.737 | 0.022 | 9.984e+06 | 4026 | [-0.035, +0.001] | [-0.049, +0.000] | not shown equivalent | inconclusive |
| HE | 8 | 1 | trained_at_stop | 3 | 0.821 | 0.014 | 0.733 | 0.026 | 7.546e+05 | 5.326e+04 | [-0.034, +0.001] | [-0.052, -0.001] | not shown equivalent | inconclusive |
| HE | 8 | 4 | trained_at_stop | 3 | 0.821 | 0.014 | 0.732 | 0.023 | 2.7e+06 | 1.489e+04 | [-0.035, +0.002] | [-0.056, -0.005] | not shown equivalent | inconclusive |
| RA | full | 1 | trained_at_stop | 3 | 0.843 | 0.013 | 0.763 | 0.042 | 2.059e+10 |  |  |  |  |  |
| RA | full | 1 | untrained | 3 | 0.844 | 0.015 | 0.768 | 0.032 |  |  | [-0.012, +0.014] | [-0.014, +0.027] | equivalent | inconclusive |
| RA | full | 1 | feature_map_only | 3 | 0.833 | 0.011 | 0.768 | 0.026 |  |  | [-0.029, +0.008] | [-0.020, +0.034] | not shown equivalent | inconclusive |
| RA | 16 | 1 | trained_at_stop | 3 | 0.830 | 0.013 | 0.757 | 0.025 | 6.602e+05 | 3.118e+04 | [-0.030, +0.003] | [-0.054, +0.040] | not shown equivalent | inconclusive |
| RA | 16 | 4 | trained_at_stop | 3 | 0.827 | 0.011 | 0.747 | 0.031 | 5.289e+06 | 3893 | [-0.030, -0.001] | [-0.055, +0.018] | not shown equivalent | lower |
| RA | 8 | 1 | trained_at_stop | 3 | 0.831 | 0.011 | 0.748 | 0.021 | 2.893e+05 | 7.116e+04 | [-0.026, +0.000] | [-0.050, +0.018] | not shown equivalent | inconclusive |
| RA | 8 | 4 | trained_at_stop | 3 | 0.842 | 0.016 | 0.763 | 0.035 | 8.577e+05 | 2.4e+04 | [-0.015, +0.012] | [-0.018, +0.021] | equivalent | inconclusive |
