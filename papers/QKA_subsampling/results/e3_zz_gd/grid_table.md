# e3_zz_gd: COMPLETE SWEEP

Sweep `e3_zz_gd_20261105-170751`, 130/130 runs, code bd09765 / 173b01dd09cc. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 0.994 | 0.014 | 8.717e+06 |  |  |  |  |  |
| HE | full | 1 | untrained | 5 | 0.927 | 0.061 | 0.880 | 0.075 |  |  | [-0.148, -0.021] | [-0.203, -0.038] | not shown equivalent | lower |
| HE | full | 1 | feature_map_only | 5 | 1.000 | 0.000 | 1.000 | 0.000 |  |  | [+0.000, +0.000] | [+0.000, +0.025] | equivalent | inconclusive |
| HE | 32 | 1 | trained_at_stop | 5 | 0.997 | 0.007 | 0.969 | 0.038 | 9.571e+05 | 9.108 | [-0.014, +0.000] | [-0.069, +0.000] | not shown equivalent | inconclusive |
| HE | 32 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 0.994 | 0.014 | 4.4e+06 | 1.981 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| HE | 32 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 0.994 | 0.014 | 8.185e+06 | 1.065 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| HE | 16 | 1 | trained_at_stop | 5 | 0.995 | 0.010 | 0.962 | 0.051 | 3.244e+05 | 26.868 | [-0.020, +0.000] | [-0.094, +0.000] | not shown equivalent | inconclusive |
| HE | 16 | 4 | trained_at_stop | 5 | 0.995 | 0.010 | 0.962 | 0.051 | 1.147e+06 | 7.597 | [-0.020, +0.000] | [-0.088, +0.000] | not shown equivalent | inconclusive |
| HE | 16 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 0.994 | 0.014 | 2.481e+06 | 3.513 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| HE | 8 | 1 | trained_at_stop | 5 | 0.990 | 0.023 | 0.944 | 0.075 | 6.733e+04 | 129.457 | [-0.040, +0.000] | [-0.132, +0.000] | not shown equivalent | inconclusive |
| HE | 8 | 4 | trained_at_stop | 5 | 0.998 | 0.003 | 0.981 | 0.017 | 1.927e+05 | 45.229 | [-0.009, +0.000] | [-0.044, +0.000] | equivalent | inconclusive |
| HE | 8 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 0.981 | 0.017 | 5.088e+05 | 17.131 | [+0.000, +0.000] | [-0.038, +0.000] | equivalent | inconclusive |
| HE | 4 | 1 | trained_at_stop | 5 | 0.948 | 0.088 | 0.868 | 0.092 | 1.164e+04 | 748.720 | [-0.152, -0.004] | [-0.232, -0.044] | not shown equivalent | lower |
| HE | 4 | 4 | trained_at_stop | 5 | 0.956 | 0.051 | 0.893 | 0.057 | 3.923e+04 | 222.225 | [-0.109, -0.003] | [-0.178, -0.038] | not shown equivalent | lower |
| HE | 4 | 8 | trained_at_stop | 5 | 0.955 | 0.060 | 0.905 | 0.059 | 9.608e+04 | 90.728 | [-0.111, +0.000] | [-0.160, -0.025] | not shown equivalent | inconclusive |
| RA | full | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 4.724e+06 |  |  |  |  |  |
| RA | full | 1 | untrained | 5 | 0.954 | 0.051 | 0.887 | 0.079 |  |  | [-0.103, -0.003] | [-0.196, -0.038] | not shown equivalent | lower |
| RA | full | 1 | feature_map_only | 5 | 1.000 | 0.000 | 1.000 | 0.000 |  |  | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 32 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 5.079e+05 | 9.301 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 32 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 3.385e+06 | 1.396 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 32 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 4.857e+06 | 0.973 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 16 | 1 | trained_at_stop | 5 | 0.995 | 0.012 | 0.981 | 0.042 | 9.912e+04 | 47.661 | [-0.025, +0.000] | [-0.069, +0.000] | not shown equivalent | inconclusive |
| RA | 16 | 4 | trained_at_stop | 5 | 0.988 | 0.028 | 0.975 | 0.057 | 6.499e+05 | 7.269 | [-0.048, +0.000] | [-0.085, +0.000] | not shown equivalent | inconclusive |
| RA | 16 | 8 | trained_at_stop | 5 | 0.986 | 0.031 | 0.975 | 0.057 | 1.557e+06 | 3.034 | [-0.053, +0.000] | [-0.090, +0.000] | not shown equivalent | inconclusive |
| RA | 8 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 0.994 | 0.014 | 4.116e+04 | 114.776 | [+0.000, +0.000] | [-0.025, +0.000] | equivalent | inconclusive |
| RA | 8 | 4 | trained_at_stop | 5 | 0.977 | 0.052 | 0.962 | 0.085 | 1.16e+05 | 40.714 | [-0.085, +0.000] | [-0.127, +0.000] | not shown equivalent | inconclusive |
| RA | 8 | 8 | trained_at_stop | 5 | 0.981 | 0.042 | 0.949 | 0.081 | 2.863e+05 | 16.502 | [-0.067, +0.000] | [-0.136, +0.000] | not shown equivalent | inconclusive |
| RA | 4 | 1 | trained_at_stop | 5 | 0.967 | 0.057 | 0.918 | 0.073 | 5652 | 835.839 | [-0.098, +0.000] | [-0.159, -0.019] | not shown equivalent | inconclusive |
| RA | 4 | 4 | trained_at_stop | 5 | 0.958 | 0.059 | 0.924 | 0.091 | 2.482e+04 | 190.368 | [-0.107, -0.001] | [-0.163, -0.006] | not shown equivalent | lower |
| RA | 4 | 8 | trained_at_stop | 5 | 0.963 | 0.054 | 0.924 | 0.091 | 3.6e+04 | 131.227 | [-0.105, +0.000] | [-0.163, -0.006] | not shown equivalent | inconclusive |
