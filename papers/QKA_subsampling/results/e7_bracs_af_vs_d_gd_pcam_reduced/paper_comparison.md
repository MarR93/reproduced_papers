# e7_bracs_af_vs_d_gd_pcam_reduced: paper (one value per cell) vs reproduction (mean ± std over seeds)

| ansatz | k | s | paper ROC AUC | reproduced ROC AUC | paper F1 | reproduced F1 | paper speed-up | reproduced speed-up | verdict vs full (ours) |
|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | 0.775 | 0.836 ± 0.003 | 0.778 | 0.759 ± 0.026 | 1.0 | 1.0 |  |
| HE | 16 | 1 | 0.789 | 0.821 ± 0.015 | 0.776 | 0.724 ± 0.027 | 178.4 | 31180.5 | not shown equivalent |
| HE | 16 | 4 | 0.782 | 0.820 ± 0.014 | 0.782 | 0.737 ± 0.022 | 42.3 | 4025.6 | not shown equivalent |
| HE | 8 | 1 | 0.751 | 0.821 ± 0.014 | 0.782 | 0.733 ± 0.026 | 351.8 | 53262.6 | not shown equivalent |
| HE | 8 | 4 | 0.775 | 0.821 ± 0.014 | 0.782 | 0.732 ± 0.023 | 88.2 | 14885.8 | not shown equivalent |
| RA | full | 1 | 0.783 | 0.843 ± 0.013 | 0.778 | 0.763 ± 0.042 | 1.0 | 1.0 |  |
| RA | 16 | 1 | 0.791 | 0.830 ± 0.013 | 0.782 | 0.757 ± 0.025 | 80.1 | 31180.5 | not shown equivalent |
| RA | 16 | 4 | 0.783 | 0.827 ± 0.011 | 0.770 | 0.747 ± 0.031 | 19.8 | 3892.6 | not shown equivalent |
| RA | 8 | 1 | 0.767 | 0.831 ± 0.011 | 0.772 | 0.748 ± 0.021 | 149.2 | 71161.1 | not shown equivalent |
| RA | 8 | 4 | 0.795 | 0.842 ± 0.016 | 0.778 | 0.763 ± 0.035 | 37.6 | 24002.3 | equivalent |
