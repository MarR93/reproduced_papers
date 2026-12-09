"""Values read from the paper's figures, for comparison plots and tables.

Source: Caro et al., Nat. Commun. 13, 4919 (2022), arXiv:2111.05292 v2.
Recorded in LOG.md "Experiment Inventory" during Phase 1; values are read
from the figures (no tables are published), so they carry reading error.
"""

from __future__ import annotations

# Fig. 3a: minimum training-set size for accurate compilation of the QFT
# (||U - V||_F^2 < 1e-5) on at least 1 of 8 / 7 of 8 runs, n = 3..9.
FIG3A_N_MIN = {
    "computational_basis": {
        "1of8": {3: 6, 4: 9, 5: 11, 6: 12, 7: 14, 8: 16, 9: 18},
        "7of8": {3: 7, 4: 12, 5: 13, 6: 19, 7: 21, 8: 23, 9: 27},
    },
    "haar": {
        "1of8": dict.fromkeys(range(3, 10), 3),
        "7of8": dict.fromkeys(range(3, 10), 4),
    },
}
