# e4_coset_spsa: COMPLETE SWEEP

Sweep `e4_coset_spsa_20261105-165434`, 130/130 runs, code bd09765 / 173b01dd09cc. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | trained_at_stop | 5 | 0.994 | 0.011 | 0.932 | 0.055 | 2.58e+06 |  |  |  |  |  |
| HE | full | 1 | untrained | 5 | 0.731 | 0.132 | 0.674 | 0.105 |  |  | [-0.394, -0.141] | [-0.373, -0.157] | not shown equivalent | lower |
| HE | full | 1 | feature_map_only | 5 | 0.816 | 0.046 | 0.262 | 0.132 |  |  | [-0.263, -0.104] | [-0.757, -0.579] | not shown equivalent | lower |
| HE | 32 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 4.714e+05 | 5.473 | [+0.000, +0.023] | [+0.019, +0.130] | not shown equivalent | inconclusive |
| HE | 32 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 2.025e+06 | 1.274 | [+0.000, +0.024] | [+0.018, +0.129] | not shown equivalent | inconclusive |
| HE | 32 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 4.095e+06 | 0.630 | [+0.000, +0.022] | [+0.018, +0.129] | not shown equivalent | inconclusive |
| HE | 16 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.112e+05 | 23.194 | [+0.000, +0.023] | [+0.019, +0.130] | not shown equivalent | inconclusive |
| HE | 16 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 5.227e+05 | 4.936 | [+0.000, +0.024] | [+0.018, +0.127] | not shown equivalent | inconclusive |
| HE | 16 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.042e+06 | 2.476 | [+0.000, +0.024] | [+0.018, +0.130] | not shown equivalent | inconclusive |
| HE | 8 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 3.034e+04 | 85.036 | [+0.000, +0.023] | [+0.019, +0.128] | not shown equivalent | inconclusive |
| HE | 8 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.289e+05 | 20.018 | [+0.000, +0.024] | [+0.018, +0.130] | not shown equivalent | inconclusive |
| HE | 8 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 2.576e+05 | 10.014 | [+0.000, +0.024] | [+0.018, +0.129] | not shown equivalent | inconclusive |
| HE | 4 | 1 | trained_at_stop | 5 | 0.747 | 0.146 | 0.681 | 0.115 | 4410 | 585.045 | [-0.380, -0.108] | [-0.359, -0.149] | not shown equivalent | lower |
| HE | 4 | 4 | trained_at_stop | 5 | 0.771 | 0.118 | 0.693 | 0.119 | 1.313e+04 | 196.458 | [-0.341, -0.117] | [-0.371, -0.129] | not shown equivalent | lower |
| HE | 4 | 8 | trained_at_stop | 5 | 0.770 | 0.100 | 0.686 | 0.095 | 2.912e+04 | 88.610 | [-0.336, -0.120] | [-0.358, -0.144] | not shown equivalent | lower |
| RA | full | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 4.246e+06 |  |  |  |  |  |
| RA | full | 1 | untrained | 5 | 0.891 | 0.132 | 0.773 | 0.140 |  |  | [-0.240, -0.024] | [-0.364, -0.115] | not shown equivalent | lower |
| RA | full | 1 | feature_map_only | 5 | 0.816 | 0.046 | 0.262 | 0.132 |  |  | [-0.266, -0.111] | [-0.852, -0.625] | not shown equivalent | lower |
| RA | 32 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 4.568e+05 | 9.295 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 32 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 2.122e+06 | 2.001 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 32 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 3.933e+06 | 1.080 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 16 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 8.683e+04 | 48.902 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 16 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 4.617e+05 | 9.198 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 16 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.014e+06 | 4.186 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 8 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 3.014e+04 | 140.889 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 8 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.247e+05 | 34.064 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 8 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 2.442e+05 | 17.388 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 4 | 1 | trained_at_stop | 5 | 0.940 | 0.083 | 0.849 | 0.125 | 4410 | 962.873 | [-0.145, -0.002] | [-0.271, -0.044] | not shown equivalent | lower |
| RA | 4 | 4 | trained_at_stop | 5 | 0.931 | 0.100 | 0.817 | 0.125 | 1.788e+04 | 237.424 | [-0.174, -0.008] | [-0.304, -0.080] | not shown equivalent | lower |
| RA | 4 | 8 | trained_at_stop | 5 | 0.918 | 0.104 | 0.805 | 0.117 | 2.425e+04 | 175.107 | [-0.186, -0.016] | [-0.312, -0.099] | not shown equivalent | lower |
