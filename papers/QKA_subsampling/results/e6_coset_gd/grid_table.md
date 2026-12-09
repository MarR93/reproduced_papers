# e6_coset_gd: COMPLETE SWEEP

Sweep `e6_coset_gd_20261105-172747`, 130/130 runs, code bd09765 / 173b01dd09cc. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.058e+08 |  |  |  |  |  |
| HE | full | 1 | untrained | 5 | 0.731 | 0.132 | 0.674 | 0.105 |  |  | [-0.402, -0.144] | [-0.437, -0.220] | not shown equivalent | lower |
| HE | full | 1 | feature_map_only | 5 | 0.816 | 0.046 | 0.262 | 0.132 |  |  | [-0.267, -0.114] | [-0.851, -0.622] | not shown equivalent | lower |
| HE | 32 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 9.66e+06 | 10.951 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| HE | 32 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 3.701e+07 | 2.859 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| HE | 32 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 7.171e+07 | 1.475 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| HE | 16 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.95e+06 | 54.247 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| HE | 16 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.01e+07 | 10.474 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| HE | 16 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 2.066e+07 | 5.121 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| HE | 8 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 6.314e+05 | 167.549 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| HE | 8 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 2.402e+06 | 44.039 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| HE | 8 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 4.851e+06 | 21.807 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| HE | 4 | 1 | trained_at_stop | 5 | 0.783 | 0.126 | 0.699 | 0.117 | 8.7e+04 | 1216 | [-0.337, -0.095] | [-0.414, -0.185] | not shown equivalent | lower |
| HE | 4 | 4 | trained_at_stop | 5 | 0.770 | 0.130 | 0.699 | 0.129 | 2.539e+05 | 416.667 | [-0.355, -0.110] | [-0.421, -0.184] | not shown equivalent | lower |
| HE | 4 | 8 | trained_at_stop | 5 | 0.773 | 0.118 | 0.693 | 0.106 | 5.629e+05 | 187.933 | [-0.352, -0.111] | [-0.418, -0.201] | not shown equivalent | lower |
| RA | full | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 5.472e+07 |  |  |  |  |  |
| RA | full | 1 | untrained | 5 | 0.891 | 0.132 | 0.773 | 0.140 |  |  | [-0.240, -0.024] | [-0.364, -0.115] | not shown equivalent | lower |
| RA | full | 1 | feature_map_only | 5 | 0.816 | 0.046 | 0.262 | 0.132 |  |  | [-0.266, -0.111] | [-0.852, -0.625] | not shown equivalent | lower |
| RA | 32 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 4.598e+06 | 11.901 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 32 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.933e+07 | 2.831 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 32 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 3.859e+07 | 1.418 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 16 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 9.965e+05 | 54.913 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 16 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 5.098e+06 | 10.734 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 16 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 8.836e+06 | 6.193 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 8 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 3.155e+05 | 173.437 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 8 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.224e+06 | 44.692 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 8 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 2.457e+06 | 22.273 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 4 | 1 | trained_at_stop | 5 | 0.913 | 0.127 | 0.799 | 0.151 | 4.41e+04 | 1241 | [-0.209, -0.008] | [-0.344, -0.081] | not shown equivalent | lower |
| RA | 4 | 4 | trained_at_stop | 5 | 0.920 | 0.101 | 0.811 | 0.120 | 1.788e+05 | 305.958 | [-0.184, -0.017] | [-0.308, -0.093] | not shown equivalent | lower |
| RA | 4 | 8 | trained_at_stop | 5 | 0.906 | 0.127 | 0.798 | 0.145 | 2.425e+05 | 225.653 | [-0.220, -0.018] | [-0.343, -0.092] | not shown equivalent | lower |
