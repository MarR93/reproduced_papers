# e2_zz_adam: paper (one value per cell) vs reproduction (mean ± std over seeds)

| ansatz | k | s | paper ROC AUC | reproduced ROC AUC | paper F1 | reproduced F1 | paper speed-up | reproduced speed-up | verdict vs full (ours) |
|---|---|---|---|---|---|---|---|---|---|
| HE | full | 1 | 0.985 | 0.945 ± 0.087 | 0.931 | 0.875 ± 0.110 | 1.0 | 1.0 |  |
| HE | 32 | 1 | 0.970 | 0.970 ± 0.041 | 0.741 | 0.905 ± 0.074 | 2.8 | 7.3 | not shown equivalent |
| HE | 32 | 4 | 0.915 | 0.943 ± 0.084 | 0.824 | 0.868 ± 0.124 | 2.0 | 1.5 | not shown equivalent |
| HE | 32 | 8 | 0.960 | 0.971 ± 0.031 | 0.862 | 0.937 ± 0.054 | 12.4 | 0.4 | not shown equivalent |
| HE | 16 | 1 | 0.950 | 0.948 ± 0.074 | 0.856 | 0.887 ± 0.125 | 54.9 | 28.2 | not shown equivalent |
| HE | 16 | 4 | 0.955 | 0.978 ± 0.024 | 0.862 | 0.918 ± 0.057 | 3.2 | 7.3 | not shown equivalent |
| HE | 16 | 8 | 0.980 | 0.979 ± 0.020 | 0.931 | 0.924 ± 0.057 | 6.8 | 1.5 | not shown equivalent |
| HE | 8 | 1 | 0.980 | 0.987 ± 0.015 | 0.931 | 0.944 ± 0.026 | 17775.3 | 52.7 | not shown equivalent |
| HE | 8 | 4 | 0.975 | 0.953 ± 0.081 | 0.966 | 0.894 ± 0.100 | 8.9 | 29.3 | not shown equivalent |
| HE | 8 | 8 | 0.975 | 0.986 ± 0.011 | 0.862 | 0.950 ± 0.042 | 38.6 | 9.0 | not shown equivalent |
| HE | 4 | 1 | 0.915 | 0.967 ± 0.067 | 0.794 | 0.912 ± 0.110 | 101912.0 | 245.7 | not shown equivalent |
| HE | 4 | 4 | 0.985 | 0.996 ± 0.003 | 0.931 | 0.956 ± 0.028 | 41.2 | 86.6 | not shown equivalent |
| HE | 4 | 8 | 0.955 | 0.964 ± 0.074 | 0.862 | 0.919 ± 0.112 | 17.7 | 33.1 | not shown equivalent |
| RA | full | 1 | 0.910 | 0.960 ± 0.050 | 0.533 | 0.918 ± 0.079 | 1.0 | 1.0 |  |
| RA | 32 | 1 | 0.940 | 0.966 ± 0.046 | 0.899 | 0.937 ± 0.059 | 6.2 | 8.1 | not shown equivalent |
| RA | 32 | 4 | 0.965 | 0.945 ± 0.065 | 0.824 | 0.887 ± 0.119 | 4.0 | 4.4 | not shown equivalent |
| RA | 32 | 8 | 0.905 | 0.966 ± 0.059 | 0.800 | 0.918 ± 0.087 | 0.0 | 1.5 | not shown equivalent |
| RA | 16 | 1 | 0.870 | 0.966 ± 0.036 | 0.694 | 0.944 ± 0.051 | 5.3 | 19.7 | not shown equivalent |
| RA | 16 | 4 | 0.985 | 0.959 ± 0.043 | 0.862 | 0.906 ± 0.081 | 5.1 | 5.6 | not shown equivalent |
| RA | 16 | 8 | 0.975 | 0.965 ± 0.041 | 0.862 | 0.904 ± 0.107 | 0.4 | 3.3 | not shown equivalent |
| RA | 8 | 1 | 0.850 | 0.978 ± 0.049 | 0.800 | 0.950 ± 0.048 | 1902.8 | 103.5 | not shown equivalent |
| RA | 8 | 4 | 0.915 | 0.957 ± 0.051 | 0.815 | 0.912 ± 0.084 | 0.9 | 30.5 | not shown equivalent |
| RA | 8 | 8 | 0.870 | 0.957 ± 0.042 | 0.794 | 0.887 ± 0.105 | 0.5 | 13.6 | not shown equivalent |
| RA | 4 | 1 | 0.895 | 0.968 ± 0.053 | 0.824 | 0.931 ± 0.079 | 3018.2 | 713.2 | not shown equivalent |
| RA | 4 | 4 | 0.970 | 0.964 ± 0.055 | 0.966 | 0.924 ± 0.097 | 10.9 | 144.3 | not shown equivalent |
| RA | 4 | 8 | 0.930 | 0.971 ± 0.056 | 0.862 | 0.937 ± 0.081 | 2.0 | 60.7 | not shown equivalent |
