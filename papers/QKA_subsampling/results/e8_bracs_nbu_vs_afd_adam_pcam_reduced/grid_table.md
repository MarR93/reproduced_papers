# e8_bracs_nbu_vs_afd_adam_pcam_reduced: COMPLETE SWEEP

Sweep `e8_bracs_nbu_vs_afd_adam_pcam_reduced_20261106-114711`, 30/30 runs, code bd09765 / 173b01dd09cc. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | trained_at_stop | 3 | 0.835 | 0.026 | 0.750 | 0.028 | 2.574e+10 |  |  |  |  |  |
| HE | full | 1 | untrained | 3 | 0.834 | 0.024 | 0.749 | 0.026 |  |  | [-0.005, +0.002] | [-0.012, +0.009] | equivalent | inconclusive |
| HE | full | 1 | feature_map_only | 3 | 0.833 | 0.022 | 0.746 | 0.037 |  |  | [-0.013, +0.010] | [-0.027, +0.018] | equivalent | inconclusive |
| HE | 16 | 1 | trained_at_stop | 3 | 0.836 | 0.025 | 0.751 | 0.025 | 5.832e+05 | 4.414e+04 | [-0.005, +0.005] | [-0.013, +0.014] | equivalent | inconclusive |
| HE | 16 | 4 | trained_at_stop | 3 | 0.835 | 0.026 | 0.749 | 0.030 | 3.421e+06 | 7524 | [-0.006, +0.004] | [-0.009, +0.008] | equivalent | inconclusive |
| HE | 8 | 1 | trained_at_stop | 3 | 0.837 | 0.022 | 0.758 | 0.024 | 1.27e+05 | 2.027e+05 | [-0.004, +0.007] | [-0.001, +0.019] | equivalent | inconclusive |
| HE | 8 | 4 | trained_at_stop | 3 | 0.837 | 0.024 | 0.753 | 0.024 | 5.957e+05 | 4.321e+04 | [-0.004, +0.008] | [-0.008, +0.014] | equivalent | inconclusive |
| RA | full | 1 | trained_at_stop | 3 | 0.837 | 0.028 | 0.746 | 0.032 | 1.175e+10 |  |  |  |  |  |
| RA | full | 1 | untrained | 3 | 0.838 | 0.028 | 0.750 | 0.035 |  |  | [-0.003, +0.006] | [-0.006, +0.015] | equivalent | inconclusive |
| RA | full | 1 | feature_map_only | 3 | 0.833 | 0.022 | 0.746 | 0.037 |  |  | [-0.014, +0.008] | [-0.023, +0.020] | equivalent | inconclusive |
| RA | 16 | 1 | trained_at_stop | 3 | 0.835 | 0.024 | 0.752 | 0.029 | 4.362e+05 | 2.693e+04 | [-0.008, +0.003] | [-0.005, +0.018] | equivalent | inconclusive |
| RA | 16 | 4 | trained_at_stop | 3 | 0.834 | 0.026 | 0.752 | 0.031 | 1.614e+06 | 7280 | [-0.007, +0.001] | [-0.005, +0.017] | equivalent | inconclusive |
| RA | 8 | 1 | trained_at_stop | 3 | 0.836 | 0.029 | 0.750 | 0.032 | 4.669e+04 | 2.516e+05 | [-0.004, +0.002] | [-0.006, +0.015] | equivalent | inconclusive |
| RA | 8 | 4 | trained_at_stop | 3 | 0.843 | 0.017 | 0.752 | 0.023 | 3.597e+05 | 3.266e+04 | [-0.008, +0.027] | [-0.008, +0.023] | not shown equivalent | inconclusive |
