# e8_bracs_nbu_vs_afd_gd_pcam_reduced: COMPLETE SWEEP

Sweep `e8_bracs_nbu_vs_afd_gd_pcam_reduced_20261106-143654`, 30/30 runs, code bd09765 / 173b01dd09cc. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | trained_at_stop | 3 | 0.844 | 0.017 | 0.757 | 0.018 | 3.204e+10 |  |  |  |  |  |
| HE | full | 1 | untrained | 3 | 0.834 | 0.024 | 0.749 | 0.026 |  |  | [-0.027, +0.003] | [-0.027, +0.007] | not shown equivalent | inconclusive |
| HE | full | 1 | feature_map_only | 3 | 0.833 | 0.022 | 0.746 | 0.037 |  |  | [-0.024, +0.000] | [-0.036, +0.014] | not shown equivalent | inconclusive |
| HE | 16 | 1 | trained_at_stop | 3 | 0.835 | 0.025 | 0.751 | 0.027 | 5.478e+05 | 5.849e+04 | [-0.025, +0.003] | [-0.027, +0.009] | not shown equivalent | inconclusive |
| HE | 16 | 4 | trained_at_stop | 3 | 0.835 | 0.024 | 0.749 | 0.027 | 3.162e+06 | 1.013e+04 | [-0.025, +0.002] | [-0.027, +0.008] | not shown equivalent | inconclusive |
| HE | 8 | 1 | trained_at_stop | 3 | 0.834 | 0.025 | 0.749 | 0.025 | 1.378e+05 | 2.326e+05 | [-0.028, +0.002] | [-0.027, +0.008] | not shown equivalent | inconclusive |
| HE | 8 | 4 | trained_at_stop | 3 | 0.834 | 0.025 | 0.748 | 0.026 | 5.265e+05 | 6.085e+04 | [-0.027, +0.003] | [-0.027, +0.007] | not shown equivalent | inconclusive |
| RA | full | 1 | trained_at_stop | 3 | 0.835 | 0.024 | 0.754 | 0.020 | 1.641e+10 |  |  |  |  |  |
| RA | full | 1 | untrained | 3 | 0.838 | 0.028 | 0.750 | 0.035 |  |  | [-0.006, +0.012] | [-0.028, +0.016] | equivalent | inconclusive |
| RA | full | 1 | feature_map_only | 3 | 0.833 | 0.022 | 0.746 | 0.037 |  |  | [-0.010, +0.009] | [-0.028, +0.014] | equivalent | inconclusive |
| RA | 16 | 1 | trained_at_stop | 3 | 0.837 | 0.027 | 0.749 | 0.036 | 3.326e+05 | 4.934e+04 | [-0.006, +0.011] | [-0.030, +0.016] | equivalent | inconclusive |
| RA | 16 | 4 | trained_at_stop | 3 | 0.837 | 0.027 | 0.751 | 0.032 | 1.626e+06 | 1.009e+04 | [-0.005, +0.010] | [-0.024, +0.017] | equivalent | inconclusive |
| RA | 8 | 1 | trained_at_stop | 3 | 0.838 | 0.028 | 0.749 | 0.038 | 6.233e+04 | 2.633e+05 | [-0.006, +0.011] | [-0.032, +0.016] | equivalent | inconclusive |
| RA | 8 | 4 | trained_at_stop | 3 | 0.838 | 0.028 | 0.749 | 0.038 | 2.54e+05 | 6.461e+04 | [-0.006, +0.011] | [-0.031, +0.016] | equivalent | inconclusive |
