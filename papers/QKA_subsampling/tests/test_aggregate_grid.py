"""The vectorised bootstrap metrics agree with scikit-learn."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))

from aggregate_grid import (  # noqa: E402
    batched_roc_auc,
    batched_weighted_f1,
    stratified_resamples,
)


def test_batched_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    labels = np.repeat([-1, 1], 16)
    scores = np.round(rng.random(32), 1)  # ties on purpose
    predicted = np.where(rng.random(32) > 0.4, 1, -1)
    indices = stratified_resamples(labels, 50, rng)
    rocs = batched_roc_auc(labels[indices], scores[indices])
    f1s = batched_weighted_f1(labels[indices], predicted[indices], np.array([-1, 1]))
    for row, index in enumerate(indices):
        assert abs(rocs[row] - roc_auc_score(labels[index], scores[index])) < 1e-12
        assert (
            abs(
                f1s[row]
                - f1_score(
                    labels[index], predicted[index], average="weighted", zero_division=0
                )
            )
            < 1e-12
        )
    assert (np.sort(labels[indices], axis=1) == np.sort(labels)).all()
