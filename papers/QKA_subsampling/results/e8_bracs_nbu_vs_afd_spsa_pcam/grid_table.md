# e8_bracs_nbu_vs_afd_spsa_pcam: COMPLETE SWEEP

Sweep `e8_bracs_nbu_vs_afd_spsa_pcam_20261105-190513`, 50/50 runs, code bd09765 / 173b01dd09cc. Metric: test ROC AUC (proba) at the lowest-loss stop; mean/std over seeds (ddof 1). Delta CIs: paired bootstrap (2000 samples, seeds x stratified test points) vs full kernel of the same ansatz and seed; equivalent = ROC CI in +-0.02 and F1 CI in +-0.05.

| ansatz | k | s | arm | completed_runs | roc_auc_mean | roc_auc_std | f1_weighted_mean | f1_weighted_std | queries_to_stop_mean | speedup_mean_ratio | delta_roc_auc_ci | delta_f1_ci | verdict_vs_full | direction_roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | trained_at_stop | 5 | 0.838 | 0.022 | 0.746 | 0.028 | 2.914e+09 |  |  |  |  |  |
| HE | full | 1 | untrained | 5 | 0.831 | 0.019 | 0.749 | 0.023 |  |  | [-0.021, +0.006] | [-0.013, +0.020] | not shown equivalent | inconclusive |
| HE | full | 1 | feature_map_only | 5 | 0.829 | 0.022 | 0.748 | 0.027 |  |  | [-0.020, +0.001] | [-0.019, +0.024] | equivalent | inconclusive |
| HE | 16 | 1 | trained_at_stop | 5 | 0.831 | 0.021 | 0.754 | 0.020 | 1.064e+05 | 2.738e+04 | [-0.020, +0.006] | [-0.009, +0.028] | not shown equivalent | inconclusive |
| HE | 16 | 4 | trained_at_stop | 5 | 0.833 | 0.019 | 0.748 | 0.025 | 4.392e+05 | 6635 | [-0.019, +0.008] | [-0.017, +0.020] | equivalent | inconclusive |
| HE | 8 | 1 | trained_at_stop | 5 | 0.832 | 0.019 | 0.749 | 0.021 | 2.298e+04 | 1.268e+05 | [-0.018, +0.007] | [-0.012, +0.020] | equivalent | inconclusive |
| HE | 8 | 4 | trained_at_stop | 5 | 0.833 | 0.019 | 0.751 | 0.024 | 8.481e+04 | 3.436e+04 | [-0.020, +0.009] | [-0.012, +0.023] | equivalent | inconclusive |
| RA | full | 1 | trained_at_stop | 5 | 0.836 | 0.021 | 0.753 | 0.025 | 2.126e+09 |  |  |  |  |  |
| RA | full | 1 | untrained | 5 | 0.833 | 0.027 | 0.746 | 0.027 |  |  | [-0.016, +0.006] | [-0.019, +0.006] | equivalent | inconclusive |
| RA | full | 1 | feature_map_only | 5 | 0.829 | 0.022 | 0.748 | 0.027 |  |  | [-0.018, +0.002] | [-0.023, +0.015] | equivalent | inconclusive |
| RA | 16 | 1 | trained_at_stop | 5 | 0.835 | 0.020 | 0.750 | 0.021 | 9.684e+04 | 2.196e+04 | [-0.013, +0.010] | [-0.014, +0.009] | equivalent | inconclusive |
| RA | 16 | 4 | trained_at_stop | 5 | 0.831 | 0.024 | 0.750 | 0.035 | 4.095e+05 | 5192 | [-0.016, +0.003] | [-0.015, +0.010] | equivalent | inconclusive |
| RA | 8 | 1 | trained_at_stop | 5 | 0.834 | 0.021 | 0.756 | 0.024 | 2.224e+04 | 9.56e+04 | [-0.018, +0.012] | [-0.009, +0.018] | equivalent | inconclusive |
| RA | 8 | 4 | trained_at_stop | 5 | 0.836 | 0.020 | 0.753 | 0.025 | 8.427e+04 | 2.523e+04 | [-0.014, +0.013] | [-0.014, +0.015] | equivalent | inconclusive |
