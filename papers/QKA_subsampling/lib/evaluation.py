"""SVC evaluation of trained kernels and the classical-kernel baseline (B5).

Metrics follow the authors' ``run_QSVC``: an ``SVC(probability=True)`` on the
precomputed kernel, weighted F1 from ``predict``, ROC AUC from
``predict_proba[:, 1]``. Platt scaling makes ``predict_proba`` depend on an
internal cross-validation, so its random state is fixed to the run seed and
the ROC AUC of the deterministic ``decision_function`` is reported alongside.
"""

from __future__ import annotations

import itertools

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def kernel_svc_metrics(
    train_kernel: np.ndarray,
    train_labels: np.ndarray,
    test_kernel: np.ndarray,
    test_labels: np.ndarray,
    svc_c: float,
    seed: int,
) -> dict:
    """Fit an SVC on a precomputed kernel and score it on the test kernel.

    Parameters
    ----------
    train_kernel : numpy.ndarray
        ``(m, m)`` training kernel.
    train_labels : numpy.ndarray
        Training labels.
    test_kernel : numpy.ndarray
        ``(m_test, m)`` kernel between test and training points.
    test_labels : numpy.ndarray
        Test labels.
    svc_c : float
        Soft-margin constant.
    seed : int
        Random state of the Platt-scaling cross-validation.

    Returns
    -------
    dict
        ``roc_auc`` (from probabilities, paper convention),
        ``roc_auc_decision``, ``f1_weighted``, ``accuracy``,
        ``num_support_vectors``.
    """
    svc = SVC(kernel="precomputed", C=svc_c, probability=True, random_state=seed)
    svc.fit(train_kernel, train_labels)
    predicted = svc.predict(test_kernel)
    positive_column = list(svc.classes_).index(svc.classes_.max())
    probabilities = svc.predict_proba(test_kernel)[:, positive_column]
    decision = svc.decision_function(test_kernel)
    return {
        "roc_auc": float(roc_auc_score(test_labels, probabilities)),
        "roc_auc_decision": float(roc_auc_score(test_labels, decision)),
        "f1_weighted": float(f1_score(test_labels, predicted, average="weighted")),
        "accuracy": float(accuracy_score(test_labels, predicted)),
        "num_support_vectors": int(svc.support_.size),
        "svc_c": float(svc_c),
    }


def select_svc_c(
    train_kernel: np.ndarray,
    train_labels: np.ndarray,
    c_grid: list[float],
    validation_fraction: float,
    seed: int,
) -> tuple[float, dict]:
    """Pick ``C`` on a stratified validation split of the training kernel.

    The criterion is validation ROC AUC of the decision function; ties go to
    the smallest ``C``. The test set is never used.

    Returns
    -------
    tuple of (float, dict)
        Selected ``C`` and the validation score of every grid value.
    """
    indices = np.arange(train_labels.size)
    fit_idx, val_idx = train_test_split(
        indices, test_size=validation_fraction, stratify=train_labels, random_state=seed
    )
    scores = {}
    for svc_c in c_grid:
        svc = SVC(kernel="precomputed", C=svc_c)
        svc.fit(train_kernel[np.ix_(fit_idx, fit_idx)], train_labels[fit_idx])
        decision = svc.decision_function(train_kernel[np.ix_(val_idx, fit_idx)])
        scores[str(svc_c)] = float(roc_auc_score(train_labels[val_idx], decision))
    best = max(sorted(c_grid), key=lambda value: (scores[str(value)], -value))
    return float(best), scores


def classical_kernel_grid(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    grid: dict,
    validation_fraction: float,
    seed: int,
) -> dict:
    """Best classical-kernel SVC selected on a validation split (baseline B5).

    ``grid`` holds ``kernels`` (``linear``, ``poly2``, ``poly3``, ``rbf``),
    ``c_values`` and ``gamma_values`` (``"scale"`` or floats; ignored for
    ``linear``) for RBF, and ``poly_gamma_values`` for the polynomial kernels.
    Features are standardised with training statistics inside the pipeline.
    Polynomial kernels get a separate, smaller gamma range: with ``gamma = 10``
    a cubic kernel on 1566 standardised 10-d points did not finish in 10
    minutes in libsvm. The selected configuration is refit on the full
    training set and scored once on the test set.
    """
    fit_x, val_x, fit_y, val_y = train_test_split(
        train_features,
        train_labels,
        test_size=validation_fraction,
        stratify=train_labels,
        random_state=seed,
    )
    candidates = []
    for kernel_name in grid["kernels"]:
        if kernel_name == "linear":
            gammas = ["scale"]
        elif kernel_name.startswith("poly"):
            gammas = grid["poly_gamma_values"]
        else:
            gammas = grid["gamma_values"]
        for svc_c, gamma in itertools.product(grid["c_values"], gammas):
            candidates.append((kernel_name, float(svc_c), gamma))

    def make_svc(kernel_name, svc_c, gamma, probability=False):
        if kernel_name.startswith("poly"):
            svc = SVC(
                kernel="poly",
                degree=int(kernel_name[4:]),
                C=svc_c,
                gamma=gamma,
                probability=probability,
                random_state=seed,
            )
        else:
            svc = SVC(
                kernel=kernel_name,
                C=svc_c,
                gamma=gamma,
                probability=probability,
                random_state=seed,
            )
        return make_pipeline(StandardScaler(), svc)

    validation_scores = []
    for kernel_name, svc_c, gamma in candidates:
        svc = make_svc(kernel_name, svc_c, gamma).fit(fit_x, fit_y)
        score = roc_auc_score(val_y, svc.decision_function(val_x))
        validation_scores.append(
            {
                "kernel": kernel_name,
                "C": svc_c,
                "gamma": gamma,
                "validation_roc_auc": float(score),
            }
        )
    best = max(validation_scores, key=lambda row: row["validation_roc_auc"])
    svc = make_svc(best["kernel"], best["C"], best["gamma"], probability=True)
    svc.fit(train_features, train_labels)
    predicted = svc.predict(test_features)
    positive_column = list(svc.classes_).index(svc.classes_.max())
    return {
        "selected": best,
        "num_candidates": len(candidates),
        "validation_scores": validation_scores,
        "test": {
            "roc_auc": float(
                roc_auc_score(
                    test_labels, svc.predict_proba(test_features)[:, positive_column]
                )
            ),
            "roc_auc_decision": float(
                roc_auc_score(test_labels, svc.decision_function(test_features))
            ),
            "f1_weighted": float(f1_score(test_labels, predicted, average="weighted")),
            "accuracy": float(accuracy_score(test_labels, predicted)),
        },
    }
