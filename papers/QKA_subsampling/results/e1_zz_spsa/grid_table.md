# e1_zz_spsa: COMPLETE SWEEP

Sweep `e1_zz_spsa_20261105-165434`, 130/130 runs, code bd09765 / 173b01dd09cc. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | trained_at_stop | 5 | 0.997 | 0.003 | 0.969 | 0.022 | 1.505e+06 |  |  |  |  |  |
| HE | full | 1 | untrained | 5 | 0.927 | 0.061 | 0.880 | 0.075 |  |  | [-0.147, -0.016] | [-0.176, -0.019] | not shown equivalent | lower |
| HE | full | 1 | feature_map_only | 5 | 1.000 | 0.000 | 1.000 | 0.000 |  |  | [+0.000, +0.011] | [+0.006, +0.069] | not shown equivalent | inconclusive |
| HE | 32 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 0.981 | 0.017 | 2.122e+05 | 7.092 | [+0.000, +0.012] | [-0.013, +0.044] | equivalent | inconclusive |
| HE | 32 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 0.994 | 0.014 | 7.333e+05 | 2.052 | [+0.000, +0.011] | [+0.000, +0.063] | not shown equivalent | inconclusive |
| HE | 32 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 0.994 | 0.014 | 1.455e+06 | 1.034 | [+0.000, +0.011] | [+0.000, +0.057] | not shown equivalent | inconclusive |
| HE | 16 | 1 | trained_at_stop | 5 | 0.995 | 0.010 | 0.962 | 0.051 | 3.442e+04 | 43.724 | [-0.019, +0.009] | [-0.081, +0.057] | not shown equivalent | inconclusive |
| HE | 16 | 4 | trained_at_stop | 5 | 0.978 | 0.049 | 0.956 | 0.082 | 1.604e+05 | 9.381 | [-0.076, +0.010] | [-0.107, +0.057] | not shown equivalent | inconclusive |
| HE | 16 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 0.994 | 0.014 | 3.842e+05 | 3.917 | [+0.000, +0.011] | [+0.000, +0.063] | not shown equivalent | inconclusive |
| HE | 8 | 1 | trained_at_stop | 5 | 0.998 | 0.003 | 0.981 | 0.028 | 1.121e+04 | 134.290 | [-0.007, +0.009] | [-0.038, +0.057] | not shown equivalent | inconclusive |
| HE | 8 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 0.981 | 0.017 | 4.751e+04 | 31.673 | [+0.000, +0.010] | [-0.013, +0.044] | equivalent | inconclusive |
| HE | 8 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 0.975 | 0.014 | 7.728e+04 | 19.472 | [+0.000, +0.012] | [-0.025, +0.038] | equivalent | inconclusive |
| HE | 4 | 1 | trained_at_stop | 5 | 0.970 | 0.041 | 0.906 | 0.074 | 2052 | 733.333 | [-0.080, +0.004] | [-0.152, +0.006] | not shown equivalent | inconclusive |
| HE | 4 | 4 | trained_at_stop | 5 | 0.959 | 0.050 | 0.887 | 0.073 | 8366 | 179.862 | [-0.093, +0.000] | [-0.171, -0.013] | not shown equivalent | inconclusive |
| HE | 4 | 8 | trained_at_stop | 5 | 0.962 | 0.054 | 0.906 | 0.063 | 1.601e+04 | 93.975 | [-0.097, +0.004] | [-0.145, +0.013] | not shown equivalent | inconclusive |
| RA | full | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 0.969 | 0.039 | 1.182e+06 |  |  |  |  |  |
| RA | full | 1 | untrained | 5 | 0.954 | 0.051 | 0.887 | 0.079 |  |  | [-0.103, -0.003] | [-0.159, -0.019] | not shown equivalent | lower |
| RA | full | 1 | feature_map_only | 5 | 1.000 | 0.000 | 1.000 | 0.000 |  |  | [+0.000, +0.000] | [+0.000, +0.077] | not shown equivalent | inconclusive |
| RA | 32 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 0.987 | 0.017 | 8.303e+04 | 14.235 | [+0.000, +0.000] | [+0.000, +0.065] | not shown equivalent | inconclusive |
| RA | 32 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 0.987 | 0.028 | 8.226e+05 | 1.437 | [+0.000, +0.000] | [-0.006, +0.051] | not shown equivalent | inconclusive |
| RA | 32 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.457e+06 | 0.811 | [+0.000, +0.000] | [+0.000, +0.076] | not shown equivalent | inconclusive |
| RA | 16 | 1 | trained_at_stop | 5 | 0.980 | 0.042 | 0.949 | 0.081 | 4.018e+04 | 29.419 | [-0.067, +0.000] | [-0.073, +0.000] | not shown equivalent | inconclusive |
| RA | 16 | 4 | trained_at_stop | 5 | 0.984 | 0.035 | 0.950 | 0.096 | 1.616e+05 | 7.316 | [-0.056, +0.000] | [-0.083, +0.025] | not shown equivalent | inconclusive |
| RA | 16 | 8 | trained_at_stop | 5 | 0.985 | 0.033 | 0.955 | 0.100 | 4.683e+05 | 2.524 | [-0.056, +0.000] | [-0.089, +0.031] | not shown equivalent | inconclusive |
| RA | 8 | 1 | trained_at_stop | 5 | 0.991 | 0.019 | 0.950 | 0.061 | 9206 | 128.384 | [-0.032, +0.000] | [-0.094, +0.045] | not shown equivalent | inconclusive |
| RA | 8 | 4 | trained_at_stop | 5 | 0.981 | 0.042 | 0.981 | 0.042 | 3.481e+04 | 33.955 | [-0.072, +0.000] | [-0.019, +0.050] | not shown equivalent | inconclusive |
| RA | 8 | 8 | trained_at_stop | 5 | 0.999 | 0.002 | 0.975 | 0.026 | 9.65e+04 | 12.248 | [-0.005, +0.000] | [+0.000, +0.026] | equivalent | inconclusive |
| RA | 4 | 1 | trained_at_stop | 5 | 0.959 | 0.057 | 0.918 | 0.085 | 1836 | 643.765 | [-0.109, +0.000] | [-0.151, +0.025] | not shown equivalent | inconclusive |
| RA | 4 | 4 | trained_at_stop | 5 | 0.959 | 0.056 | 0.905 | 0.093 | 8107 | 145.790 | [-0.104, -0.003] | [-0.144, +0.009] | not shown equivalent | lower |
| RA | 4 | 8 | trained_at_stop | 5 | 0.959 | 0.056 | 0.924 | 0.091 | 1.08e+04 | 109.440 | [-0.109, +0.000] | [-0.126, +0.019] | not shown equivalent | inconclusive |
