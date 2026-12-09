# Independent grid-table verification (P3-09)

Bootstrap: 1000 samples, RNG seed 7654321; boundary tolerance 0.01. Means/stds and observed differences compared at 1e-09.

| sweep | runs | values matched | verdicts match / boundary / mismatch | max CI endpoint shift | problems |
|---|---:|---:|---|---:|---|
| e1_zz_spsa | 130 | 176 | 28 / 0 / 0 | 0.0067 | none |
| e2_zz_adam | 130 | 176 | 28 / 0 / 0 | 0.0139 | none |
| e3_zz_gd | 130 | 176 | 28 / 0 / 0 | 0.0110 | none |
| e4_coset_spsa | 130 | 176 | 28 / 0 / 0 | 0.0111 | none |
| e5_coset_adam | 130 | 176 | 27 / 1 / 0 | 0.0196 | none |
| e6_coset_gd | 130 | 176 | 28 / 0 / 0 | 0.0122 | none |
| e7_bracs_af_vs_d_spsa_pcam | 50 | 80 | 11 / 1 / 0 | 0.0038 | none |
| e7_bracs_af_vs_d_adam_pcam_reduced | 30 | 80 | 10 / 2 / 0 | 0.0035 | none |
| e7_bracs_af_vs_d_gd_pcam_reduced | 30 | 80 | 12 / 0 / 0 | 0.0082 | none |
| e8_bracs_nbu_vs_afd_spsa_pcam | 50 | 80 | 10 / 2 / 0 | 0.0033 | none |
| e8_bracs_nbu_vs_afd_adam_pcam_reduced | 30 | 80 | 12 / 0 / 0 | 0.0015 | none |
| e8_bracs_nbu_vs_afd_gd_pcam_reduced | 30 | 80 | 12 / 0 / 0 | 0.0021 | none |

Verdicts that differ (published vs independent):

- e5_coset_adam: HE k=32 s=8 trained_at_stop: not shown equivalent vs equivalent (boundary)
- e7_bracs_af_vs_d_spsa_pcam: RA k=full s=1 feature_map_only: not shown equivalent vs equivalent (boundary)
- e7_bracs_af_vs_d_adam_pcam_reduced: HE k=full s=1 feature_map_only: equivalent vs not shown equivalent (boundary)
- e7_bracs_af_vs_d_adam_pcam_reduced: RA k=full s=1 untrained: not shown equivalent vs equivalent (boundary)
- e8_bracs_nbu_vs_afd_spsa_pcam: HE k=full s=1 untrained: not shown equivalent vs equivalent (boundary)
- e8_bracs_nbu_vs_afd_spsa_pcam: HE k=full s=1 feature_map_only: equivalent vs not shown equivalent (boundary)

Overall: PASS
