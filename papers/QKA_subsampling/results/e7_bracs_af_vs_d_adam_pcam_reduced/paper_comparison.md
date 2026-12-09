# e7_bracs_af_vs_d_adam_pcam_reduced: paper (one value per cell) vs reproduction (mean ± std over seeds)

| ansatz | k | s | paper ROC AUC | reproduced ROC AUC | paper F1 | reproduced F1 | paper speed-up | reproduced speed-up | verdict vs full (ours) |
|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | 0.791 | 0.841 ± 0.010 | 0.782 | 0.759 ± 0.033 | 1.0 | 1.0 |  |
| HE | 16 | 1 | 0.777 | 0.823 ± 0.006 | 0.774 | 0.739 ± 0.024 | 182.5 | 9788.0 | not shown equivalent |
| HE | 16 | 4 | 0.787 | 0.822 ± 0.010 | 0.774 | 0.745 ± 0.024 | 45.6 | 1472.7 | not shown equivalent |
| HE | 8 | 1 | 0.789 | 0.824 ± 0.007 | 0.782 | 0.736 ± 0.016 | 361.1 | 20075.7 | not shown equivalent |
| HE | 8 | 4 | 0.784 | 0.822 ± 0.007 | 0.767 | 0.745 ± 0.027 | 89.3 | 5445.7 | not shown equivalent |
| RA | full | 1 | 0.774 | 0.837 ± 0.009 | 0.778 | 0.762 ± 0.021 | 1.0 | 1.0 |  |
| RA | 16 | 1 | 0.791 | 0.830 ± 0.011 | 0.775 | 0.751 ± 0.008 | 268.4 | 27257.0 | not shown equivalent |
| RA | 16 | 4 | 0.775 | 0.827 ± 0.010 | 0.774 | 0.747 ± 0.027 | 63.0 | 4609.3 | not shown equivalent |
| RA | 8 | 1 | 0.774 | 0.842 ± 0.017 | 0.778 | 0.749 ± 0.032 | 580.3 | 48787.0 | not shown equivalent |
| RA | 8 | 4 | 0.770 | 0.831 ± 0.017 | 0.762 | 0.735 ± 0.032 | 146.6 | 12667.9 | not shown equivalent |
