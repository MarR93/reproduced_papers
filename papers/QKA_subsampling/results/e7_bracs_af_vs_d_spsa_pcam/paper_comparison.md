# e7_bracs_af_vs_d_spsa_pcam: paper (one value per cell) vs reproduction (mean ± std over seeds)

| ansatz | k | s | paper ROC AUC | reproduced ROC AUC | paper F1 | reproduced F1 | paper speed-up | reproduced speed-up | verdict vs full (ours) |
|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | 0.793 | 0.829 ± 0.017 | 0.778 | 0.750 ± 0.026 | 1.0 | 1.0 |  |
| HE | 16 | 1 | 0.786 | 0.818 ± 0.013 | 0.778 | 0.737 ± 0.030 | 248.0 | 8159.3 | not shown equivalent |
| HE | 16 | 4 | 0.793 | 0.818 ± 0.016 | 0.778 | 0.740 ± 0.016 | 61.6 | 1598.4 | not shown equivalent |
| HE | 8 | 1 | 0.774 | 0.816 ± 0.015 | 0.774 | 0.733 ± 0.025 | 494.2 | 27158.2 | not shown equivalent |
| HE | 8 | 4 | 0.788 | 0.816 ± 0.016 | 0.781 | 0.740 ± 0.031 | 127.6 | 7967.5 | not shown equivalent |
| RA | full | 1 | 0.745 | 0.831 ± 0.018 | 0.774 | 0.754 ± 0.030 | 1.0 | 1.0 |  |
| RA | 16 | 1 | 0.779 | 0.829 ± 0.025 | 0.778 | 0.751 ± 0.038 | 291.1 | 17939.3 | equivalent |
| RA | 16 | 4 | 0.789 | 0.823 ± 0.026 | 0.763 | 0.740 ± 0.038 | 67.5 | 3654.4 | not shown equivalent |
| RA | 8 | 1 | 0.775 | 0.825 ± 0.019 | 0.774 | 0.740 ± 0.025 | 583.1 | 56185.8 | not shown equivalent |
| RA | 8 | 4 | 0.773 | 0.826 ± 0.025 | 0.763 | 0.752 ± 0.042 | 138.0 | 17895.2 | equivalent |
