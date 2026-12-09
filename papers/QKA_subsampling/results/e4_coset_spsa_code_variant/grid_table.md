# e4_coset_spsa_code_variant: COMPLETE SWEEP

Sweep `e4_coset_spsa_code_variant_20261105-184956`, 120/120 runs, code bd09765 / 173b01dd09cc. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05. Full-kernel reference runs from sweep `e4_coset_spsa_20261105-165434`.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HE | 32 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 2.372e+05 | 10.878 | [+0.000, +0.024] | [+0.018, +0.129] | not shown equivalent | inconclusive |
| HE | 32 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 2.011e+06 | 1.283 | [+0.000, +0.023] | [+0.013, +0.129] | not shown equivalent | inconclusive |
| HE | 32 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 4.75e+06 | 0.543 | [+0.000, +0.023] | [+0.019, +0.130] | not shown equivalent | inconclusive |
| HE | 16 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.248e+05 | 20.666 | [+0.000, +0.024] | [+0.018, +0.129] | not shown equivalent | inconclusive |
| HE | 16 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 5.544e+05 | 4.654 | [+0.000, +0.022] | [+0.018, +0.129] | not shown equivalent | inconclusive |
| HE | 16 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.147e+06 | 2.250 | [+0.000, +0.023] | [+0.019, +0.130] | not shown equivalent | inconclusive |
| HE | 8 | 1 | trained_at_stop | 5 | 0.985 | 0.033 | 0.958 | 0.094 | 2.559e+04 | 100.837 | [-0.053, +0.021] | [-0.046, +0.095] | not shown equivalent | inconclusive |
| HE | 8 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 0.994 | 0.014 | 1.237e+05 | 20.855 | [+0.000, +0.024] | [-0.000, +0.129] | not shown equivalent | inconclusive |
| HE | 8 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 2.63e+05 | 9.809 | [+0.000, +0.023] | [+0.019, +0.128] | not shown equivalent | inconclusive |
| HE | 4 | 1 | trained_at_stop | 5 | 0.822 | 0.178 | 0.769 | 0.180 | 4943 | 521.981 | [-0.323, -0.040] | [-0.304, -0.037] | not shown equivalent | lower |
| HE | 4 | 4 | trained_at_stop | 5 | 0.921 | 0.071 | 0.831 | 0.100 | 2.546e+04 | 101.340 | [-0.147, -0.018] | [-0.202, -0.001] | not shown equivalent | lower |
| HE | 4 | 8 | trained_at_stop | 5 | 0.848 | 0.149 | 0.774 | 0.130 | 3.171e+04 | 81.367 | [-0.280, -0.035] | [-0.270, -0.030] | not shown equivalent | lower |
| RA | 32 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 3.791e+05 | 11.200 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 32 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 2.231e+06 | 1.903 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 32 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 4.428e+06 | 0.959 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 16 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.128e+05 | 37.660 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 16 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 5.342e+05 | 7.948 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 16 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.104e+06 | 3.848 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 8 | 1 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 2.754e+04 | 154.212 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 8 | 4 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 1.059e+05 | 40.094 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 8 | 8 | trained_at_stop | 5 | 1.000 | 0.000 | 1.000 | 0.000 | 2.642e+05 | 16.070 | [+0.000, +0.000] | [+0.000, +0.000] | equivalent | inconclusive |
| RA | 4 | 1 | trained_at_stop | 5 | 0.993 | 0.016 | 0.962 | 0.052 | 4856 | 874.366 | [-0.030, +0.000] | [-0.095, +0.000] | not shown equivalent | inconclusive |
| RA | 4 | 4 | trained_at_stop | 5 | 0.915 | 0.137 | 0.843 | 0.196 | 2.187e+04 | 194.128 | [-0.211, -0.002] | [-0.330, -0.019] | not shown equivalent | lower |
| RA | 4 | 8 | trained_at_stop | 5 | 0.916 | 0.143 | 0.850 | 0.190 | 2.987e+04 | 142.179 | [-0.229, +0.000] | [-0.328, -0.012] | not shown equivalent | inconclusive |
