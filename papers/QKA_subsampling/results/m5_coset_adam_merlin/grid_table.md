# m5_coset_adam_merlin: COMPLETE SWEEP

Sweep `m5_coset_adam_merlin_20261109-135355`, 65/65 runs, code bd09765 / ea1d3015d41f. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mesh | full | 1 | trained_at_stop | 5 | 0.814 | 0.261 | 0.791 | 0.218 | 5.345e+07 |  |  |  |  |  |
| mesh | full | 1 | untrained | 5 | 0.486 | 0.104 | 0.417 | 0.186 |  |  | [-0.594, -0.039] | [-0.604, -0.128] | not shown equivalent | lower |
| mesh | full | 1 | feature_map_only | 5 | 0.465 | 0.037 | 0.406 | 0.169 |  |  | [-0.555, -0.123] | [-0.620, -0.149] | not shown equivalent | lower |
| mesh | 32 | 1 | trained_at_stop | 5 | 0.959 | 0.059 | 0.850 | 0.182 | 5.311e+06 | 10.065 | [-0.022, +0.380] | [-0.096, +0.267] | not shown equivalent | inconclusive |
| mesh | 32 | 4 | trained_at_stop | 5 | 0.689 | 0.199 | 0.483 | 0.249 | 1.483e+07 | 3.605 | [-0.217, -0.036] | [-0.539, -0.093] | not shown equivalent | lower |
| mesh | 32 | 8 | trained_at_stop | 5 | 0.564 | 0.229 | 0.503 | 0.303 | 3.969e+07 | 1.347 | [-0.384, -0.117] | [-0.563, -0.011] | not shown equivalent | lower |
| mesh | 16 | 1 | trained_at_stop | 5 | 0.713 | 0.253 | 0.557 | 0.299 | 1.219e+06 | 43.856 | [-0.193, -0.029] | [-0.517, -0.018] | not shown equivalent | lower |
| mesh | 16 | 4 | trained_at_stop | 5 | 0.556 | 0.237 | 0.461 | 0.260 | 3.682e+06 | 14.516 | [-0.433, -0.099] | [-0.592, -0.034] | not shown equivalent | lower |
| mesh | 16 | 8 | trained_at_stop | 5 | 0.513 | 0.094 | 0.461 | 0.204 | 9.899e+06 | 5.400 | [-0.502, -0.105] | [-0.579, -0.119] | not shown equivalent | lower |
| mesh | 8 | 1 | trained_at_stop | 5 | 0.759 | 0.186 | 0.575 | 0.222 | 3.47e+05 | 154.042 | [-0.286, +0.229] | [-0.429, +0.044] | not shown equivalent | inconclusive |
| mesh | 8 | 4 | trained_at_stop | 5 | 0.699 | 0.117 | 0.490 | 0.222 | 1.403e+06 | 38.088 | [-0.365, +0.184] | [-0.594, -0.022] | not shown equivalent | inconclusive |
| mesh | 8 | 8 | trained_at_stop | 5 | 0.506 | 0.207 | 0.496 | 0.211 | 1.755e+06 | 30.458 | [-0.514, -0.116] | [-0.558, -0.049] | not shown equivalent | lower |
| mesh | 4 | 1 | trained_at_stop | 5 | 0.545 | 0.180 | 0.478 | 0.251 | 4.716e+04 | 1133 | [-0.427, -0.112] | [-0.597, -0.017] | not shown equivalent | lower |
| mesh | 4 | 4 | trained_at_stop | 5 | 0.833 | 0.087 | 0.620 | 0.305 | 3.179e+05 | 168.162 | [-0.188, +0.297] | [-0.467, +0.160] | not shown equivalent | inconclusive |
| mesh | 4 | 8 | trained_at_stop | 5 | 0.874 | 0.080 | 0.781 | 0.128 | 6.832e+05 | 78.239 | [-0.088, +0.248] | [-0.143, +0.160] | not shown equivalent | inconclusive |
