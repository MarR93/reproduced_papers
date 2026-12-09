# e8_bracs_nbu_vs_afd_gd_pcam_reduced: paper (one value per cell) vs reproduction (mean ± std over seeds)

| ansatz | k | s | paper ROC AUC | reproduced ROC AUC | paper F1 | reproduced F1 | paper speed-up | reproduced speed-up | verdict vs full (ours) |
|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | 0.822 | 0.844 ± 0.017 | 0.823 | 0.757 ± 0.018 | 1.0 | 1.0 |  |
| HE | 16 | 1 | 0.836 | 0.835 ± 0.025 | 0.826 | 0.751 ± 0.027 | 178.7 | 58494.2 | not shown equivalent |
| HE | 16 | 4 | 0.837 | 0.835 ± 0.024 | 0.828 | 0.749 ± 0.027 | 42.1 | 10133.3 | not shown equivalent |
| HE | 8 | 1 | 0.835 | 0.834 ± 0.025 | 0.828 | 0.749 ± 0.025 | 355.4 | 232583.9 | not shown equivalent |
| HE | 8 | 4 | 0.839 | 0.834 ± 0.025 | 0.821 | 0.748 ± 0.026 | 90.2 | 60850.4 | not shown equivalent |
| RA | full | 1 | 0.833 | 0.835 ± 0.024 | 0.822 | 0.754 ± 0.020 | 1.0 | 1.0 |  |
| RA | 16 | 1 | 0.840 | 0.837 ± 0.027 | 0.822 | 0.749 ± 0.036 | 433.5 | 49336.0 | equivalent |
| RA | 16 | 4 | 0.835 | 0.837 ± 0.027 | 0.819 | 0.751 ± 0.032 | 111.9 | 10091.5 | equivalent |
| RA | 8 | 1 | 0.843 | 0.838 ± 0.028 | 0.824 | 0.749 ± 0.038 | 862.8 | 263302.6 | equivalent |
| RA | 8 | 4 | 0.834 | 0.838 ± 0.028 | 0.836 | 0.749 ± 0.038 | 207.6 | 64606.6 | equivalent |
