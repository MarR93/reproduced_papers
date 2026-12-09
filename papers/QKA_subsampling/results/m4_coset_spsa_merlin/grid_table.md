# m4_coset_spsa_merlin: COMPLETE SWEEP

Sweep `m4_coset_spsa_merlin_20261109-134630`, 65/65 runs, code bd09765 / ea1d3015d41f. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mesh | full | 1 | trained_at_stop | 5 | 0.952 | 0.033 | 0.870 | 0.084 | 4.394e+06 |  |  |  |  |  |
| mesh | full | 1 | untrained | 5 | 0.486 | 0.104 | 0.417 | 0.186 |  |  | [-0.590, -0.347] | [-0.581, -0.320] | not shown equivalent | lower |
| mesh | full | 1 | feature_map_only | 5 | 0.465 | 0.037 | 0.406 | 0.169 |  |  | [-0.601, -0.366] | [-0.575, -0.352] | not shown equivalent | lower |
| mesh | 32 | 1 | trained_at_stop | 5 | 0.927 | 0.107 | 0.870 | 0.125 | 5.056e+05 | 8.690 | [-0.124, +0.059] | [-0.084, +0.076] | not shown equivalent | inconclusive |
| mesh | 32 | 4 | trained_at_stop | 5 | 0.929 | 0.077 | 0.870 | 0.124 | 2.27e+06 | 1.936 | [-0.105, +0.061] | [-0.102, +0.088] | not shown equivalent | inconclusive |
| mesh | 32 | 8 | trained_at_stop | 5 | 0.931 | 0.090 | 0.856 | 0.182 | 4.657e+06 | 0.944 | [-0.121, +0.066] | [-0.205, +0.118] | not shown equivalent | inconclusive |
| mesh | 16 | 1 | trained_at_stop | 5 | 0.800 | 0.131 | 0.593 | 0.303 | 1.36e+05 | 32.307 | [-0.301, -0.038] | [-0.487, -0.089] | not shown equivalent | lower |
| mesh | 16 | 4 | trained_at_stop | 5 | 0.500 | 0.247 | 0.512 | 0.241 | 3.784e+05 | 11.611 | [-0.657, -0.220] | [-0.522, -0.202] | not shown equivalent | lower |
| mesh | 16 | 8 | trained_at_stop | 5 | 0.574 | 0.273 | 0.541 | 0.262 | 8.663e+05 | 5.072 | [-0.614, -0.128] | [-0.506, -0.168] | not shown equivalent | lower |
| mesh | 8 | 1 | trained_at_stop | 5 | 0.503 | 0.124 | 0.419 | 0.186 | 1.462e+04 | 300.631 | [-0.598, -0.316] | [-0.580, -0.326] | not shown equivalent | lower |
| mesh | 8 | 4 | trained_at_stop | 5 | 0.509 | 0.129 | 0.423 | 0.172 | 6.975e+04 | 62.993 | [-0.597, -0.303] | [-0.564, -0.332] | not shown equivalent | lower |
| mesh | 8 | 8 | trained_at_stop | 5 | 0.469 | 0.104 | 0.437 | 0.184 | 1.941e+05 | 22.641 | [-0.613, -0.357] | [-0.558, -0.319] | not shown equivalent | lower |
| mesh | 4 | 1 | trained_at_stop | 5 | 0.492 | 0.103 | 0.424 | 0.192 | 1926 | 2281 | [-0.592, -0.333] | [-0.581, -0.321] | not shown equivalent | lower |
| mesh | 4 | 4 | trained_at_stop | 5 | 0.487 | 0.100 | 0.416 | 0.166 | 1.647e+04 | 266.731 | [-0.597, -0.340] | [-0.568, -0.335] | not shown equivalent | lower |
| mesh | 4 | 8 | trained_at_stop | 5 | 0.493 | 0.108 | 0.416 | 0.166 | 3.928e+04 | 111.855 | [-0.595, -0.333] | [-0.565, -0.335] | not shown equivalent | lower |
