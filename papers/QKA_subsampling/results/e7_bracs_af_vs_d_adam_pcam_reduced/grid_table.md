# e7_bracs_af_vs_d_adam_pcam_reduced: COMPLETE SWEEP

Sweep `e7_bracs_af_vs_d_adam_pcam_reduced_20261105-192225`, 30/30 runs, code bd09765 / 173b01dd09cc. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | trained_at_stop | 3 | 0.841 | 0.010 | 0.759 | 0.033 | 1.452e+10 |  |  |  |  |  |
| HE | full | 1 | untrained | 3 | 0.823 | 0.011 | 0.729 | 0.028 |  |  | [-0.039, +0.001] | [-0.057, -0.005] | not shown equivalent | inconclusive |
| HE | full | 1 | feature_map_only | 3 | 0.833 | 0.011 | 0.768 | 0.026 |  |  | [-0.020, +0.005] | [-0.012, +0.031] | equivalent | inconclusive |
| HE | 16 | 1 | trained_at_stop | 3 | 0.823 | 0.006 | 0.739 | 0.024 | 1.484e+06 | 9788 | [-0.036, -0.004] | [-0.045, +0.003] | not shown equivalent | lower |
| HE | 16 | 4 | trained_at_stop | 3 | 0.822 | 0.010 | 0.745 | 0.024 | 9.863e+06 | 1473 | [-0.041, -0.003] | [-0.050, +0.017] | not shown equivalent | lower |
| HE | 8 | 1 | trained_at_stop | 3 | 0.824 | 0.007 | 0.736 | 0.016 | 7.235e+05 | 2.008e+04 | [-0.035, -0.002] | [-0.055, +0.006] | not shown equivalent | lower |
| HE | 8 | 4 | trained_at_stop | 3 | 0.822 | 0.007 | 0.745 | 0.027 | 2.667e+06 | 5446 | [-0.039, -0.004] | [-0.046, +0.015] | not shown equivalent | lower |
| RA | full | 1 | trained_at_stop | 3 | 0.837 | 0.009 | 0.762 | 0.021 | 1.757e+10 |  |  |  |  |  |
| RA | full | 1 | untrained | 3 | 0.844 | 0.015 | 0.768 | 0.032 |  |  | [-0.005, +0.020] | [-0.009, +0.024] | not shown equivalent | inconclusive |
| RA | full | 1 | feature_map_only | 3 | 0.833 | 0.011 | 0.768 | 0.026 |  |  | [-0.016, +0.009] | [-0.016, +0.028] | equivalent | inconclusive |
| RA | 16 | 1 | trained_at_stop | 3 | 0.830 | 0.011 | 0.751 | 0.008 | 6.445e+05 | 2.726e+04 | [-0.028, +0.011] | [-0.033, +0.007] | not shown equivalent | inconclusive |
| RA | 16 | 4 | trained_at_stop | 3 | 0.827 | 0.010 | 0.747 | 0.027 | 3.811e+06 | 4609 | [-0.030, +0.008] | [-0.040, +0.009] | not shown equivalent | inconclusive |
| RA | 8 | 1 | trained_at_stop | 3 | 0.842 | 0.017 | 0.749 | 0.032 | 3.601e+05 | 4.879e+04 | [-0.012, +0.022] | [-0.035, +0.009] | not shown equivalent | inconclusive |
| RA | 8 | 4 | trained_at_stop | 3 | 0.831 | 0.017 | 0.735 | 0.032 | 1.387e+06 | 1.267e+04 | [-0.028, +0.018] | [-0.048, -0.008] | not shown equivalent | inconclusive |
