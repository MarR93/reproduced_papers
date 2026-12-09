# m6_coset_gd_merlin: COMPLETE SWEEP

Sweep `m6_coset_gd_merlin_20261109-135508`, 65/65 runs, code bd09765 / ea1d3015d41f. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mesh | full | 1 | trained_at_stop | 5 | 0.996 | 0.008 | 0.963 | 0.040 | 8.022e+07 |  |  |  |  |  |
| mesh | full | 1 | untrained | 5 | 0.486 | 0.104 | 0.417 | 0.186 |  |  | [-0.629, -0.398] | [-0.696, -0.400] | not shown equivalent | lower |
| mesh | full | 1 | feature_map_only | 5 | 0.465 | 0.037 | 0.406 | 0.169 |  |  | [-0.631, -0.425] | [-0.695, -0.419] | not shown equivalent | lower |
| mesh | 32 | 1 | trained_at_stop | 5 | 0.906 | 0.121 | 0.753 | 0.257 | 7.429e+06 | 10.798 | [-0.211, -0.002] | [-0.430, -0.020] | not shown equivalent | lower |
| mesh | 32 | 4 | trained_at_stop | 5 | 0.892 | 0.116 | 0.745 | 0.333 | 3.176e+07 | 2.526 | [-0.224, -0.012] | [-0.482, +0.013] | not shown equivalent | lower |
| mesh | 32 | 8 | trained_at_stop | 5 | 0.905 | 0.098 | 0.820 | 0.197 | 6.554e+07 | 1.224 | [-0.186, -0.013] | [-0.314, +0.013] | not shown equivalent | lower |
| mesh | 16 | 1 | trained_at_stop | 5 | 0.468 | 0.212 | 0.515 | 0.226 | 1.501e+06 | 53.457 | [-0.701, -0.346] | [-0.633, -0.283] | not shown equivalent | lower |
| mesh | 16 | 4 | trained_at_stop | 5 | 0.506 | 0.244 | 0.524 | 0.250 | 5.111e+06 | 15.695 | [-0.684, -0.276] | [-0.642, -0.258] | not shown equivalent | lower |
| mesh | 16 | 8 | trained_at_stop | 5 | 0.524 | 0.281 | 0.559 | 0.284 | 1.222e+07 | 6.562 | [-0.682, -0.221] | [-0.619, -0.196] | not shown equivalent | lower |
| mesh | 8 | 1 | trained_at_stop | 5 | 0.502 | 0.121 | 0.418 | 0.185 | 2.656e+05 | 301.996 | [-0.628, -0.374] | [-0.696, -0.403] | not shown equivalent | lower |
| mesh | 8 | 4 | trained_at_stop | 5 | 0.515 | 0.130 | 0.418 | 0.185 | 1.023e+06 | 78.408 | [-0.616, -0.355] | [-0.696, -0.399] | not shown equivalent | lower |
| mesh | 8 | 8 | trained_at_stop | 5 | 0.480 | 0.108 | 0.412 | 0.180 | 2.846e+06 | 28.181 | [-0.639, -0.397] | [-0.698, -0.410] | not shown equivalent | lower |
| mesh | 4 | 1 | trained_at_stop | 5 | 0.488 | 0.105 | 0.411 | 0.179 | 2.825e+04 | 2840 | [-0.630, -0.393] | [-0.702, -0.416] | not shown equivalent | lower |
| mesh | 4 | 4 | trained_at_stop | 5 | 0.488 | 0.103 | 0.411 | 0.179 | 2.501e+05 | 320.785 | [-0.628, -0.392] | [-0.697, -0.410] | not shown equivalent | lower |
| mesh | 4 | 8 | trained_at_stop | 5 | 0.490 | 0.103 | 0.411 | 0.179 | 5.762e+05 | 139.227 | [-0.628, -0.395] | [-0.703, -0.411] | not shown equivalent | lower |
