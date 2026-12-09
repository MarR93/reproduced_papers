# e8_bracs_nbu_vs_afd_adam_pcam_reduced: paper (one value per cell) vs reproduction (mean ± std over seeds)

| ansatz | k | s | paper ROC AUC | reproduced ROC AUC | paper F1 | reproduced F1 | paper speed-up | reproduced speed-up | verdict vs full (ours) |
|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | 0.834 | 0.835 ± 0.026 | 0.826 | 0.750 ± 0.028 | 1.0 | 1.0 |  |
| HE | 16 | 1 | 0.833 | 0.836 ± 0.025 | 0.824 | 0.751 ± 0.025 | 182.6 | 44139.3 | equivalent |
| HE | 16 | 4 | 0.850 | 0.835 ± 0.026 | 0.823 | 0.749 ± 0.030 | 43.1 | 7523.7 | equivalent |
| HE | 8 | 1 | 0.826 | 0.837 ± 0.022 | 0.824 | 0.758 ± 0.024 | 365.0 | 202680.3 | equivalent |
| HE | 8 | 4 | 0.840 | 0.837 ± 0.024 | 0.824 | 0.753 ± 0.024 | 93.9 | 43211.0 | equivalent |
| RA | full | 1 | 0.830 | 0.837 ± 0.028 | 0.824 | 0.746 ± 0.032 | 1.0 | 1.0 |  |
| RA | 16 | 1 | 0.841 | 0.835 ± 0.024 | 0.821 | 0.752 ± 0.029 | 449.1 | 26930.8 | equivalent |
| RA | 16 | 4 | 0.833 | 0.834 ± 0.026 | 0.819 | 0.752 ± 0.031 | 111.2 | 7280.1 | equivalent |
| RA | 8 | 1 | 0.848 | 0.836 ± 0.029 | 0.821 | 0.750 ± 0.032 | 895.9 | 251648.2 | equivalent |
| RA | 8 | 4 | 0.830 | 0.843 ± 0.017 | 0.822 | 0.752 ± 0.023 | 224.1 | 32660.7 | not shown equivalent |
