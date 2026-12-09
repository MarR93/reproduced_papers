# MerLin adaptation vs gate-based reproduction (test ROC AUC, 5 seeds)

Criteria predeclared in LOG.md 'Phase 4 Adaptation Plan': (1) photonic full kernel within ±0.05 of the gate full kernel (HE/RA mean); (2) fraction of k ≥ 8 cells with ROC AUC CI below 0 within ±0.25 of the gate fraction; (3) all photonic sub-kernel paired median speed-ups > 1. Gate rows pool HE and RA; photonic rows use the single mesh ansatz.

| MerLin sweep | full ROC AUC (MerLin / gate) | (1) | lower frac. k≥8 (MerLin / gate) | (2) | speed-up range (MerLin / gate) | (3) | equivalent (MerLin / gate) | untrained (MerLin / gate) | feature map only (MerLin / gate) | outcome |
|---|---|---|---|---|---|---|---|---|---|---|
| m1_zz_spsa_merlin | 0.765 / 0.998 | no | 0.00 / 0.00 | yes | 1.3–923.5 / 0.6–1162.7 | yes | 0/12 / 4/24 | 0.761 / 0.940 | 0.752 / 1.000 | sub-sampling behaviour preserved, absolute accuracy differs |
| m2_zz_adam_merlin | 0.764 / 0.953 | no | 0.00 / 0.00 | yes | 0.6–399.2 / 0.2–928.9 | no | 0/12 / 0/24 | 0.761 / 0.940 | 0.752 / 1.000 | not preserved |
| m3_zz_gd_merlin | 0.766 / 1.000 | no | 0.00 / 0.00 | yes | 1.3–1000.0 / 0.6–875.4 | yes | 0/12 / 9/24 | 0.761 / 0.940 | 0.752 / 1.000 | sub-sampling behaviour preserved, absolute accuracy differs |
| m4_coset_spsa_merlin | 0.952 / 0.997 | yes | 0.67 / 0.00 | no | 1.0–2768.0 / 0.5–866.1 | no | 0/12 / 9/24 | 0.486 / 0.811 | 0.465 / 0.816 | not preserved |
| m5_coset_adam_merlin | 0.814 / 1.000 | no | 0.67 / 0.11 | no | 2.0–793.7 / 0.8–585.8 | yes | 0/12 / 14/24 | 0.486 / 0.811 | 0.465 / 0.816 | not preserved |
| m6_coset_gd_merlin | 0.996 / 1.000 | yes | 1.00 / 0.00 | no | 1.2–3200.0 / 1.4–1251.0 | yes | 0/12 / 18/24 | 0.486 / 0.811 | 0.465 / 0.816 | not preserved |
| m7_bracs_af_vs_d_spsa_pcam_merlin | 0.826 / 0.830 | yes | 0.00 / 0.25 | yes | 1495.1–27063.0 / 1396.9–52993.3 | yes | 2/4 / 2/8 | 0.823 / 0.823 | 0.819 / 0.823 | preserved |
| m8_bracs_nbu_vs_afd_spsa_pcam_merlin | 0.840 / 0.837 | yes | 0.00 / 0.00 | yes | 2805.7–48005.3 / 4171.6–134068.0 | yes | 4/4 / 7/8 | 0.837 / 0.832 | 0.829 / 0.829 | preserved |
