# c3_scaling_zz_spsa: COMPLETE SWEEP

Sweep `c3_scaling_zz_spsa_20261105-185438`, 75/75 runs, code bd09765 / 173b01dd09cc. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | trained_at_stop | 5 | 0.994 | 0.012 | 0.981 | 0.017 | 1.672e+07 |  |  |  |  |  |
| HE | full | 1 | untrained | 5 | 0.940 | 0.042 | 0.849 | 0.103 |  |  | [-0.113, -0.012] | [-0.233, -0.044] | not shown equivalent | lower |
| HE | full | 1 | feature_map_only | 5 | 1.000 | 0.000 | 1.000 | 0.000 |  |  | [+0.000, +0.026] | [+0.000, +0.044] | not shown equivalent | inconclusive |
| HE | 16 | 1 | trained_at_stop | 5 | 0.998 | 0.003 | 0.981 | 0.017 | 4.104e+04 | 407.458 | [+0.000, +0.020] | [-0.025, +0.025] | not shown equivalent | inconclusive |
| HE | 16 | 4 | trained_at_stop | 5 | 0.999 | 0.002 | 0.994 | 0.014 | 1.535e+05 | 108.936 | [+0.000, +0.024] | [+0.000, +0.038] | not shown equivalent | inconclusive |
| HE | full | 1 | trained_at_stop | 5 | 0.991 | 0.015 | 0.962 | 0.026 | 4.718e+07 |  |  |  |  |  |
| HE | full | 1 | untrained | 5 | 0.939 | 0.062 | 0.887 | 0.082 |  |  | [-0.115, -0.004] | [-0.152, -0.012] | not shown equivalent | lower |
| HE | full | 1 | feature_map_only | 5 | 1.000 | 0.000 | 1.000 | 0.000 |  |  | [+0.000, +0.034] | [+0.006, +0.075] | not shown equivalent | inconclusive |
| HE | 16 | 1 | trained_at_stop | 5 | 0.998 | 0.003 | 0.988 | 0.028 | 4.313e+04 | 1094 | [+0.000, +0.027] | [-0.012, +0.063] | not shown equivalent | inconclusive |
| HE | 16 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.953e+05 | 241.639 | [+0.000, +0.034] | [+0.006, +0.076] | not shown equivalent | inconclusive |
| HE | full | 1 | trained_at_stop | 5 | 0.997 | 0.003 | 0.969 | 0.022 | 1.505e+06 |  |  |  |  |  |
| HE | full | 1 | untrained | 5 | 0.927 | 0.061 | 0.880 | 0.075 |  |  | [-0.142, -0.016] | [-0.173, -0.013] | not shown equivalent | lower |
| HE | full | 1 | feature_map_only | 5 | 1.000 | 0.000 | 1.000 | 0.000 |  |  | [+0.000, +0.010] | [+0.006, +0.069] | not shown equivalent | inconclusive |
| HE | 16 | 1 | trained_at_stop | 5 | 0.995 | 0.010 | 0.962 | 0.051 | 3.442e+04 | 43.724 | [-0.020, +0.009] | [-0.075, +0.051] | not shown equivalent | inconclusive |
| HE | 16 | 4 | trained_at_stop | 5 | 0.978 | 0.049 | 0.956 | 0.082 | 1.604e+05 | 9.381 | [-0.074, +0.009] | [-0.114, +0.057] | not shown equivalent | inconclusive |
| HE | full | 1 | trained_at_stop | 5 | 0.998 | 0.003 | 0.987 | 0.017 | 2.914e+08 |  |  |  |  |  |
| HE | full | 1 | untrained | 5 | 0.956 | 0.028 | 0.887 | 0.065 |  |  | [-0.084, -0.012] | [-0.171, -0.032] | not shown equivalent | lower |
| HE | full | 1 | feature_map_only | 5 | 1.000 | 0.000 | 1.000 | 0.000 |  |  | [+0.000, +0.008] | [+0.000, +0.038] | equivalent | inconclusive |
| HE | 16 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 4.838e+04 | 6023 | [+0.000, +0.009] | [+0.000, +0.038] | equivalent | inconclusive |
| HE | 16 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.791e+05 | 1627 | [+0.000, +0.009] | [+0.000, +0.038] | equivalent | inconclusive |
| HE | full | 1 | trained_at_stop | 5 | 0.980 | 0.028 | 0.975 | 0.034 | 3.025e+06 |  |  |  |  |  |
| HE | full | 1 | untrained | 5 | 0.892 | 0.100 | 0.830 | 0.158 |  |  | [-0.173, -0.016] | [-0.267, -0.038] | not shown equivalent | lower |
| HE | full | 1 | feature_map_only | 5 | 1.000 | 0.000 | 0.994 | 0.014 |  |  | [+0.000, +0.062] | [+0.000, +0.051] | not shown equivalent | inconclusive |
| HE | 16 | 1 | trained_at_stop | 5 | 0.977 | 0.042 | 0.956 | 0.053 | 2.758e+04 | 109.713 | [-0.066, +0.047] | [-0.090, +0.032] | not shown equivalent | inconclusive |
| HE | 16 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 0.994 | 0.014 | 1.711e+05 | 17.685 | [+0.000, +0.069] | [+0.000, +0.057] | not shown equivalent | inconclusive |
