# e2_zz_adam: COMPLETE SWEEP

Sweep `e2_zz_adam_20261105-170538`, 130/130 runs, code bd09765 / 173b01dd09cc. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | trained_at_stop | 5 | 0.945 | 0.087 | 0.875 | 0.110 | 3.504e+06 |  |  |  |  |  |
| HE | full | 1 | untrained | 5 | 0.927 | 0.061 | 0.880 | 0.075 |  |  | [-0.062, +0.034] | [-0.076, +0.101] | not shown equivalent | inconclusive |
| HE | full | 1 | feature_map_only | 5 | 1.000 | 0.000 | 1.000 | 0.000 |  |  | [+0.002, +0.148] | [+0.044, +0.240] | not shown equivalent | higher |
| HE | 32 | 1 | trained_at_stop | 5 | 0.970 | 0.041 | 0.905 | 0.074 | 4.789e+05 | 7.316 | [-0.023, +0.104] | [-0.039, +0.117] | not shown equivalent | inconclusive |
| HE | 32 | 4 | trained_at_stop | 5 | 0.943 | 0.084 | 0.868 | 0.124 | 2.314e+06 | 1.514 | [-0.021, +0.015] | [-0.038, +0.020] | not shown equivalent | inconclusive |
| HE | 32 | 8 | trained_at_stop | 5 | 0.971 | 0.031 | 0.937 | 0.054 | 8.149e+06 | 0.430 | [-0.030, +0.122] | [-0.026, +0.189] | not shown equivalent | inconclusive |
| HE | 16 | 1 | trained_at_stop | 5 | 0.948 | 0.074 | 0.887 | 0.125 | 1.244e+05 | 28.157 | [-0.021, +0.032] | [-0.038, +0.064] | not shown equivalent | inconclusive |
| HE | 16 | 4 | trained_at_stop | 5 | 0.978 | 0.024 | 0.918 | 0.057 | 4.782e+05 | 7.328 | [-0.009, +0.115] | [-0.013, +0.129] | not shown equivalent | inconclusive |
| HE | 16 | 8 | trained_at_stop | 5 | 0.979 | 0.020 | 0.924 | 0.057 | 2.321e+06 | 1.510 | [-0.023, +0.130] | [-0.052, +0.200] | not shown equivalent | inconclusive |
| HE | 8 | 1 | trained_at_stop | 5 | 0.987 | 0.015 | 0.944 | 0.026 | 6.654e+04 | 52.655 | [-0.002, +0.121] | [+0.006, +0.153] | not shown equivalent | inconclusive |
| HE | 8 | 4 | trained_at_stop | 5 | 0.953 | 0.081 | 0.894 | 0.100 | 1.196e+05 | 29.304 | [-0.012, +0.031] | [-0.007, +0.051] | not shown equivalent | inconclusive |
| HE | 8 | 8 | trained_at_stop | 5 | 0.986 | 0.011 | 0.950 | 0.042 | 3.884e+05 | 9.021 | [-0.016, +0.139] | [-0.007, +0.210] | not shown equivalent | inconclusive |
| HE | 4 | 1 | trained_at_stop | 5 | 0.967 | 0.067 | 0.912 | 0.110 | 1.426e+04 | 245.722 | [+0.000, +0.059] | [-0.008, +0.087] | not shown equivalent | inconclusive |
| HE | 4 | 4 | trained_at_stop | 5 | 0.996 | 0.003 | 0.956 | 0.028 | 4.047e+04 | 86.573 | [-0.003, +0.141] | [-0.012, +0.200] | not shown equivalent | inconclusive |
| HE | 4 | 8 | trained_at_stop | 5 | 0.964 | 0.074 | 0.919 | 0.112 | 1.059e+05 | 33.082 | [-0.020, +0.066] | [-0.012, +0.100] | not shown equivalent | inconclusive |
| RA | full | 1 | trained_at_stop | 5 | 0.960 | 0.050 | 0.918 | 0.079 | 3.004e+06 |  |  |  |  |  |
| RA | full | 1 | untrained | 5 | 0.954 | 0.051 | 0.887 | 0.079 |  |  | [-0.026, +0.016] | [-0.082, +0.003] | not shown equivalent | inconclusive |
| RA | full | 1 | feature_map_only | 5 | 1.000 | 0.000 | 1.000 | 0.000 |  |  | [+0.002, +0.100] | [+0.013, +0.165] | not shown equivalent | higher |
| RA | 32 | 1 | trained_at_stop | 5 | 0.966 | 0.046 | 0.937 | 0.059 | 3.723e+05 | 8.069 | [-0.023, +0.037] | [-0.025, +0.067] | not shown equivalent | inconclusive |
| RA | 32 | 4 | trained_at_stop | 5 | 0.945 | 0.065 | 0.887 | 0.119 | 6.892e+05 | 4.359 | [-0.052, +0.016] | [-0.088, +0.000] | not shown equivalent | inconclusive |
| RA | 32 | 8 | trained_at_stop | 5 | 0.966 | 0.059 | 0.918 | 0.087 | 1.978e+06 | 1.518 | [-0.028, +0.045] | [-0.059, +0.064] | not shown equivalent | inconclusive |
| RA | 16 | 1 | trained_at_stop | 5 | 0.966 | 0.036 | 0.944 | 0.051 | 1.527e+05 | 19.672 | [-0.024, +0.045] | [-0.025, +0.096] | not shown equivalent | inconclusive |
| RA | 16 | 4 | trained_at_stop | 5 | 0.959 | 0.043 | 0.906 | 0.081 | 5.331e+05 | 5.635 | [-0.022, +0.021] | [-0.048, +0.019] | not shown equivalent | inconclusive |
| RA | 16 | 8 | trained_at_stop | 5 | 0.965 | 0.041 | 0.904 | 0.107 | 8.986e+05 | 3.343 | [-0.007, +0.027] | [-0.067, +0.025] | not shown equivalent | inconclusive |
| RA | 8 | 1 | trained_at_stop | 5 | 0.978 | 0.049 | 0.950 | 0.048 | 2.903e+04 | 103.482 | [-0.011, +0.052] | [-0.044, +0.113] | not shown equivalent | inconclusive |
| RA | 8 | 4 | trained_at_stop | 5 | 0.957 | 0.051 | 0.912 | 0.084 | 9.838e+04 | 30.536 | [-0.051, +0.049] | [-0.076, +0.064] | not shown equivalent | inconclusive |
| RA | 8 | 8 | trained_at_stop | 5 | 0.957 | 0.042 | 0.887 | 0.105 | 2.214e+05 | 13.571 | [-0.032, +0.033] | [-0.089, +0.014] | not shown equivalent | inconclusive |
| RA | 4 | 1 | trained_at_stop | 5 | 0.968 | 0.053 | 0.931 | 0.079 | 4212 | 713.231 | [-0.018, +0.034] | [-0.051, +0.082] | not shown equivalent | inconclusive |
| RA | 4 | 4 | trained_at_stop | 5 | 0.964 | 0.055 | 0.924 | 0.097 | 2.082e+04 | 144.274 | [-0.017, +0.024] | [-0.048, +0.056] | not shown equivalent | inconclusive |
| RA | 4 | 8 | trained_at_stop | 5 | 0.971 | 0.056 | 0.937 | 0.081 | 4.951e+04 | 60.681 | [-0.021, +0.048] | [-0.063, +0.113] | not shown equivalent | inconclusive |
