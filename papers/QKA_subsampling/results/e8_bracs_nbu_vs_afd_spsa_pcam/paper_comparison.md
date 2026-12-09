# e8_bracs_nbu_vs_afd_spsa_pcam: paper (one value per cell) vs reproduction (mean ± std over seeds)

| ansatz | k | s | paper ROC AUC | reproduced ROC AUC | paper F1 | reproduced F1 | paper speed-up | reproduced speed-up | verdict vs full (ours) |
|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | 0.844 | 0.838 ± 0.022 | 0.822 | 0.746 ± 0.028 | 1.0 | 1.0 |  |
| HE | 16 | 1 | 0.834 | 0.831 ± 0.021 | 0.826 | 0.754 ± 0.020 | 702.0 | 27384.5 | not shown equivalent |
| HE | 16 | 4 | 0.843 | 0.833 ± 0.019 | 0.828 | 0.748 ± 0.025 | 174.3 | 6635.1 | equivalent |
| HE | 8 | 1 | 0.833 | 0.832 ± 0.019 | 0.822 | 0.749 ± 0.021 | 1382.5 | 126799.0 | equivalent |
| HE | 8 | 4 | 0.836 | 0.833 ± 0.019 | 0.828 | 0.751 ± 0.024 | 350.6 | 34362.3 | equivalent |
| RA | full | 1 | 0.830 | 0.836 ± 0.021 | 0.820 | 0.753 ± 0.025 | 1.0 | 1.0 |  |
| RA | 16 | 1 | 0.837 | 0.835 ± 0.020 | 0.819 | 0.750 ± 0.021 | 790.3 | 21958.0 | equivalent |
| RA | 16 | 4 | 0.833 | 0.831 ± 0.024 | 0.820 | 0.750 ± 0.035 | 194.8 | 5192.2 | equivalent |
| RA | 8 | 1 | 0.841 | 0.834 ± 0.021 | 0.822 | 0.756 ± 0.024 | 1593.0 | 95598.3 | equivalent |
| RA | 8 | 4 | 0.831 | 0.836 ± 0.020 | 0.821 | 0.753 ± 0.025 | 371.0 | 25233.7 | equivalent |
