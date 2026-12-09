# e5_coset_adam: COMPLETE SWEEP

Sweep `e5_coset_adam_20261105-172310`, 130/130 runs, code bd09765 / 173b01dd09cc. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 7.132e+07 |  |  |  |  |  |
| HE | full | 1 | untrained | 5 | 0.731 | 0.132 | 0.674 | 0.105 |  |  | [-0.402, -0.144] | [-0.437, -0.220] | not shown equivalent | lower |
| HE | full | 1 | feature_map_only | 5 | 0.816 | 0.046 | 0.262 | 0.132 |  |  | [-0.267, -0.114] | [-0.851, -0.622] | not shown equivalent | lower |
| HE | 32 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 6.966e+06 | 10.238 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| HE | 32 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 3.277e+07 | 2.176 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| HE | 32 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 0.987 | 0.028 | 5.252e+07 | 1.358 | [+0.000, +0.000] | [-0.050, +0.000] | not shown equivalent | inconclusive |
| HE | 16 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.425e+06 | 50.035 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| HE | 16 | 4 | trained_at_stop | 5 | 0.995 | 0.011 | 0.981 | 0.042 | 7.114e+06 | 10.026 | [-0.020, +0.000] | [-0.066, +0.000] | not shown equivalent | inconclusive |
| HE | 16 | 8 | trained_at_stop | 5 | 0.984 | 0.016 | 0.913 | 0.071 | 1.135e+07 | 6.284 | [-0.042, -0.001] | [-0.165, -0.019] | not shown equivalent | lower |
| HE | 8 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 0.981 | 0.028 | 4.756e+05 | 149.960 | [+0.000, +0.000] | [-0.057, +0.000] | not shown equivalent | inconclusive |
| HE | 8 | 4 | trained_at_stop | 5 | 0.993 | 0.016 | 0.936 | 0.075 | 1.254e+06 | 56.884 | [-0.027, +0.000] | [-0.140, -0.006] | not shown equivalent | inconclusive |
| HE | 8 | 8 | trained_at_stop | 5 | 0.959 | 0.072 | 0.885 | 0.135 | 2.635e+06 | 27.064 | [-0.118, -0.002] | [-0.240, -0.031] | not shown equivalent | lower |
| HE | 4 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.153e+05 | 618.825 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| HE | 4 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 3.707e+05 | 192.384 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| HE | 4 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 7.535e+05 | 94.655 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | full | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 3.145e+07 |  |  |  |  |  |
| RA | full | 1 | untrained | 5 | 0.891 | 0.132 | 0.773 | 0.140 |  |  | [-0.240, -0.024] | [-0.364, -0.115] | not shown equivalent | lower |
| RA | full | 1 | feature_map_only | 5 | 0.816 | 0.046 | 0.262 | 0.132 |  |  | [-0.266, -0.111] | [-0.852, -0.625] | not shown equivalent | lower |
| RA | 32 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 4.025e+06 | 7.814 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 32 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.501e+07 | 2.096 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 32 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 0.994 | 0.014 | 3.114e+07 | 1.010 | [+0.000, +0.000] | [-0.025, +0.000] | equivalent | inconclusive |
| RA | 16 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.029e+06 | 30.549 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 16 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 0.994 | 0.014 | 3.424e+06 | 9.183 | [+0.000, +0.000] | [-0.030, +0.000] | equivalent | inconclusive |
| RA | 16 | 8 | trained_at_stop | 5 | 0.952 | 0.108 | 0.912 | 0.180 | 7.305e+06 | 4.305 | [-0.164, +0.000] | [-0.267, +0.000] | not shown equivalent | inconclusive |
| RA | 8 | 1 | trained_at_stop | 5 | 0.991 | 0.020 | 0.969 | 0.054 | 2.399e+05 | 131.102 | [-0.034, +0.000] | [-0.088, +0.000] | not shown equivalent | inconclusive |
| RA | 8 | 4 | trained_at_stop | 5 | 0.994 | 0.009 | 0.956 | 0.061 | 7.802e+05 | 40.307 | [-0.021, +0.000] | [-0.107, +0.000] | not shown equivalent | inconclusive |
| RA | 8 | 8 | trained_at_stop | 5 | 0.998 | 0.004 | 0.969 | 0.044 | 1.72e+06 | 18.281 | [-0.009, +0.000] | [-0.081, +0.000] | not shown equivalent | inconclusive |
| RA | 4 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 5.648e+04 | 556.771 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 4 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 0.988 | 0.028 | 1.779e+05 | 176.768 | [+0.000, +0.000] | [-0.050, +0.000] | equivalent | inconclusive |
| RA | 4 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 0.994 | 0.014 | 4.159e+05 | 75.606 | [+0.000, +0.000] | [-0.025, +0.000] | equivalent | inconclusive |
