"""Aggregation of run metrics for sweeps, tables and plots.

Every number here is read from the runs' ``metrics.json`` files (never from
logs). Values keep full precision; rounding is left to the reports.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def load_metrics(metrics_path: str | Path) -> dict:
    """Read one run's ``metrics.json``."""
    return json.loads(Path(metrics_path).read_text(encoding="utf-8"))


def final_scalars(metrics: dict) -> dict[str, float]:
    """Scalar entries of ``metrics["final"]`` as floats (booleans as 0/1).

    Lists (confusion matrices) and ``None`` values are dropped.
    """
    return {
        key: float(value)
        for key, value in metrics["final"].items()
        if isinstance(value, (bool, int, float))
    }


def aggregate_runs(metrics_by_seed: dict[int, dict]) -> dict[str, dict]:
    """Mean, sample standard deviation and count of every final scalar.

    Parameters
    ----------
    metrics_by_seed : dict
        ``seed -> metrics.json`` content for the completed runs of one
        candidate.

    Returns
    -------
    dict
        ``metric -> {"mean", "std", "count", "values"}``; ``std`` is ``nan``
        for a single run.

    Raises
    ------
    ValueError
        If a run has a non-finite value or the runs report different metrics.
    """
    per_seed = {
        seed: final_scalars(metrics) for seed, metrics in metrics_by_seed.items()
    }
    names = {tuple(sorted(values)) for values in per_seed.values()}
    if len(names) != 1:
        raise ValueError(f"Runs report different final metrics: {names}")
    summary = {}
    for name in next(iter(names)):
        values = [per_seed[seed][name] for seed in sorted(per_seed)]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Non-finite {name} in {values}")
        array = np.asarray(values)
        summary[name] = {
            "mean": float(array.mean()),
            "std": float(array.std(ddof=1)) if len(array) > 1 else float("nan"),
            "count": len(values),
            "values": values,
        }
    return summary


def select_candidates(
    aggregates: dict[str, dict], metric: str, direction: str, tie_tolerance: float
) -> list[str]:
    """Candidates whose mean ``metric`` is within ``tie_tolerance`` of the best.

    Parameters
    ----------
    aggregates : dict
        ``candidate -> aggregate_runs(...)``.
    metric : str
        Final metric to rank on (for example ``validation_loss``).
    direction : str
        ``min`` or ``max``.
    tie_tolerance : float
        Absolute tolerance on the mean; every candidate inside it is returned.
    """
    if direction not in ("min", "max"):
        raise ValueError(f"direction must be 'min' or 'max', got {direction!r}")
    means = {
        candidate: values[metric]["mean"] for candidate, values in aggregates.items()
    }
    best = min(means.values()) if direction == "min" else max(means.values())
    return sorted(
        candidate
        for candidate, mean in means.items()
        if abs(mean - best) <= tie_tolerance
    )


def decompose_loss_gap(
    test_losses: np.ndarray,
    boundary_distances: np.ndarray,
    train_loss: float,
    train_margin: float,
) -> dict[str, float]:
    """Split a train-test loss gap into in-distribution and shift parts.

    The training couplings are uniform in the parameter box with points
    closer than ``train_margin`` to a phase boundary rejected; the test
    couplings are uniform with no margin. Test points with
    ``distance >= train_margin`` are therefore an i.i.d. sample of the
    training distribution, and on the sample the reported gap splits exactly
    as::

        G = (R_far - R_train) + (1 - pi) (R_near - R_far)

    where ``R_far`` / ``R_near`` are the mean test losses on retained /
    rejected points and ``pi`` the retained fraction. With ``train_margin``
    0 every test point is retained and the shift part is 0.

    Parameters
    ----------
    test_losses : numpy.ndarray
        Per-point test loss (Eq. 12: probability of the label outcome).
    boundary_distances : numpy.ndarray
        Distance of each test point to the nearest phase boundary.
    train_loss : float
        Empirical training loss of the same model.
    train_margin : float
        Boundary margin of the training sampler.

    Returns
    -------
    dict
        ``reported``, ``in_distribution`` and ``shift`` gaps, plus
        ``retained`` and ``total`` test-point counts.

    Raises
    ------
    ValueError
        If the arrays differ in length or no test point is retained.
    """
    test_losses = np.asarray(test_losses, dtype=float)
    boundary_distances = np.asarray(boundary_distances, dtype=float)
    if test_losses.shape != boundary_distances.shape:
        raise ValueError("test_losses and boundary_distances differ in shape")
    retained = boundary_distances >= train_margin
    if not retained.any():
        raise ValueError(f"No test point at distance >= {train_margin}")
    reported = float(test_losses.mean() - train_loss)
    in_distribution = float(test_losses[retained].mean() - train_loss)
    return {
        "reported": reported,
        "in_distribution": in_distribution,
        "shift": reported - in_distribution,
        "retained": int(retained.sum()),
        "total": int(len(test_losses)),
    }
