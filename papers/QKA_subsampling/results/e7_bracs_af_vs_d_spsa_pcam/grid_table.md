# e7_bracs_af_vs_d_spsa_pcam: COMPLETE SWEEP

Sweep `e7_bracs_af_vs_d_spsa_pcam_20261105-185851`, 50/50 runs, code bd09765 / 173b01dd09cc. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | trained_at_stop | 5 | 0.829 | 0.017 | 0.750 | 0.026 | 7.191e+08 |  |  |  |  |  |
| HE | full | 1 | untrained | 5 | 0.814 | 0.021 | 0.730 | 0.025 |  |  | [-0.030, +0.000] | [-0.037, -0.002] | not shown equivalent | inconclusive |
| HE | full | 1 | feature_map_only | 5 | 0.823 | 0.016 | 0.753 | 0.030 |  |  | [-0.019, +0.006] | [-0.015, +0.022] | equivalent | inconclusive |
| HE | 16 | 1 | trained_at_stop | 5 | 0.818 | 0.013 | 0.737 | 0.030 | 8.813e+04 | 8159 | [-0.026, -0.001] | [-0.034, +0.009] | not shown equivalent | lower |
| HE | 16 | 4 | trained_at_stop | 5 | 0.818 | 0.016 | 0.740 | 0.016 | 4.499e+05 | 1598 | [-0.027, +0.002] | [-0.030, +0.009] | not shown equivalent | inconclusive |
| HE | 8 | 1 | trained_at_stop | 5 | 0.816 | 0.015 | 0.733 | 0.025 | 2.648e+04 | 2.716e+04 | [-0.029, -0.001] | [-0.039, +0.003] | not shown equivalent | lower |
| HE | 8 | 4 | trained_at_stop | 5 | 0.816 | 0.016 | 0.740 | 0.031 | 9.025e+04 | 7967 | [-0.031, +0.001] | [-0.040, +0.015] | not shown equivalent | inconclusive |
| RA | full | 1 | trained_at_stop | 5 | 0.831 | 0.018 | 0.754 | 0.030 | 1.29e+09 |  |  |  |  |  |
| RA | full | 1 | untrained | 5 | 0.831 | 0.024 | 0.755 | 0.030 |  |  | [-0.012, +0.013] | [-0.020, +0.019] | equivalent | inconclusive |
| RA | full | 1 | feature_map_only | 5 | 0.823 | 0.016 | 0.753 | 0.030 |  |  | [-0.020, +0.005] | [-0.021, +0.021] | not shown equivalent | inconclusive |
| RA | 16 | 1 | trained_at_stop | 5 | 0.829 | 0.025 | 0.751 | 0.038 | 7.193e+04 | 1.794e+04 | [-0.015, +0.010] | [-0.024, +0.017] | equivalent | inconclusive |
| RA | 16 | 4 | trained_at_stop | 5 | 0.823 | 0.026 | 0.740 | 0.038 | 3.531e+05 | 3654 | [-0.029, +0.013] | [-0.040, +0.013] | not shown equivalent | inconclusive |
| RA | 8 | 1 | trained_at_stop | 5 | 0.825 | 0.019 | 0.740 | 0.025 | 2.297e+04 | 5.619e+04 | [-0.023, +0.010] | [-0.044, +0.014] | not shown equivalent | inconclusive |
| RA | 8 | 4 | trained_at_stop | 5 | 0.826 | 0.025 | 0.752 | 0.042 | 7.211e+04 | 1.79e+04 | [-0.019, +0.010] | [-0.025, +0.020] | equivalent | inconclusive |
