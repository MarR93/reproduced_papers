| n | N | system | runs | params | test acc. | train acc. | acc. gap | qubit QCNN − system [95 % CI] | verdict | median s/run |
|---|---|---|---:|---|---|---|---|---|---|---:|
| 6 | 5 | qubit QCNN | 5 | 75 | 0.721 ± 0.131 | 1.000 ± 0.000 | 0.279 ± 0.131 | — | — | 73 |
| 6 | 5 | photonic conv+pool (MerLin) | 5 | 32 | 0.481 ± 0.165 | 0.760 ± 0.219 | 0.279 ± 0.148 | +0.240 [+0.079, +0.402] | reference higher | 253 |
| 6 | 5 | majority class (test labels) | — | 0 | 0.470 | — | — | — | — | — |
| 6 | 10 | qubit QCNN | 5 | 75 | 0.764 ± 0.101 | 0.940 ± 0.134 | 0.176 ± 0.051 | — | — | 52 |
| 6 | 10 | photonic conv+pool (MerLin) | 5 | 32 | 0.448 ± 0.143 | 0.640 ± 0.182 | 0.192 ± 0.150 | +0.316 [+0.034, +0.598] | reference higher | 253 |
| 6 | 10 | majority class (test labels) | — | 0 | 0.470 | — | — | — | — | — |
| 6 | 30 | qubit QCNN | 5 | 75 | 0.810 ± 0.180 | 0.920 ± 0.179 | 0.110 ± 0.018 | — | — | 24 |
| 6 | 30 | photonic conv+pool (MerLin) | 5 | 32 | 0.586 ± 0.170 | 0.680 ± 0.195 | 0.094 ± 0.030 | +0.224 [-0.018, +0.467] | no separation | 270 |
| 6 | 30 | majority class (test labels) | — | 0 | 0.470 | — | — | — | — | — |
| 8 | 5 | qubit QCNN | 5 | 75 | 0.756 ± 0.160 | 1.000 ± 0.000 | 0.244 ± 0.160 | — | — | 37 |
| 8 | 5 | classical MLP, 8192 shots | 5 | 81 | 0.796 ± 0.159 | 1.000 ± 0.000 | 0.204 ± 0.159 | -0.040 [-0.093, +0.013] | no separation | 3 |
| 8 | 5 | qubit QCNN unshared (T=19) | 5 | 285 | 0.795 ± 0.089 | 1.000 ± 0.000 | 0.205 ± 0.089 | -0.039 [-0.142, +0.065] | no separation | 61 |
| 8 | 5 | majority class (test labels) | — | 0 | 0.470 | — | — | — | — | — |
| 8 | 10 | qubit QCNN | 5 | 75 | 0.737 ± 0.155 | 0.900 ± 0.173 | 0.163 ± 0.078 | — | — | 37 |
| 8 | 10 | classical MLP, 8192 shots | 5 | 81 | 0.865 ± 0.081 | 1.000 ± 0.000 | 0.135 ± 0.081 | -0.128 [-0.344, +0.087] | no separation | 3 |
| 8 | 10 | qubit QCNN unshared (T=19) | 5 | 285 | 0.823 ± 0.051 | 1.000 ± 0.000 | 0.177 ± 0.051 | -0.086 [-0.289, +0.116] | no separation | 58 |
| 8 | 10 | majority class (test labels) | — | 0 | 0.470 | — | — | — | — | — |
| 8 | 30 | qubit QCNN | 5 | 75 | 0.887 ± 0.028 | 0.993 ± 0.015 | 0.107 ± 0.031 | — | — | 43 |
| 8 | 30 | classical MLP, 8192 shots | 5 | 81 | 0.932 ± 0.006 | 1.000 ± 0.000 | 0.068 ± 0.006 | -0.045 [-0.073, -0.017] | system higher | 3 |
| 8 | 30 | qubit QCNN unshared (T=19) | 5 | 285 | 0.899 ± 0.020 | 1.000 ± 0.000 | 0.101 ± 0.020 | -0.013 [-0.035, +0.010] | no separation | 49 |
| 8 | 30 | photonic conv+pool (MerLin) | 3 | 36 | 0.598 ± 0.111 | 0.756 ± 0.184 | 0.158 ± 0.098 | +0.272 [-0.018, +0.562] | no separation | 10021 |
| 8 | 30 | majority class (test labels) | — | 0 | 0.470 | — | — | — | — | — |
| 10 | 5 | qubit QCNN | 5 | 105 | 0.725 ± 0.166 | 1.000 ± 0.000 | 0.275 ± 0.166 | — | — | 51 |
| 10 | 5 | majority class (test labels) | — | 0 | 0.470 | — | — | — | — | — |
| 10 | 10 | qubit QCNN | 5 | 105 | 0.774 ± 0.095 | 0.980 ± 0.045 | 0.206 ± 0.105 | — | — | 64 |
| 10 | 10 | majority class (test labels) | — | 0 | 0.470 | — | — | — | — | — |
| 10 | 30 | qubit QCNN | 5 | 105 | 0.840 ± 0.042 | 0.973 ± 0.043 | 0.133 ± 0.005 | — | — | 122 |
| 10 | 30 | majority class (test labels) | — | 0 | 0.470 | — | — | — | — | — |
| 16 | 30 | qubit QCNN | 3 | 105 | 0.830 ± 0.129 | 0.922 ± 0.135 | 0.092 ± 0.012 | — | — | 4326 |
| 16 | 30 | majority class (test labels) | — | 0 | 0.456 | — | — | — | — | — |
saved results/phase5_comparison_controls.json
