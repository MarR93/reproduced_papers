"""Each optimiser re-implementation follows the Qiskit trajectory exactly."""

from __future__ import annotations

import numpy as np
from lib.optimizers import adam, gradient_descent, spsa
from qiskit_algorithms.optimizers import ADAM, SPSA, GradientDescent
from qiskit_algorithms.utils import algorithm_globals

CURVATURE = np.array([1.0, 3.0, 0.5, 2.0])


def objective(theta: np.ndarray) -> float:
    return float(np.sum(CURVATURE * (theta - 0.3) ** 2) + np.sin(theta[0]))


THETA0 = np.array([0.4, -1.2, 2.0, 0.1])


def test_spsa_matches_qiskit():
    reference = []
    algorithm_globals.random_seed = 11
    SPSA(
        maxiter=25,
        learning_rate=0.01,
        perturbation=0.05,
        callback=lambda nfev, x, fx, step, accepted: reference.append((x.copy(), fx)),
    ).minimize(objective, THETA0)

    ours = []
    spsa(
        objective,
        THETA0,
        maxiter=25,
        learning_rate=0.01,
        perturbation=0.05,
        rng=np.random.default_rng(11),
        end_iteration=lambda record: ours.append((record.theta, record.loss)),
    )
    assert len(ours) == len(reference) == 25
    for (theta_ours, loss_ours), (theta_ref, loss_ref) in zip(ours, reference):
        np.testing.assert_allclose(theta_ours, theta_ref, rtol=0, atol=1e-12)
        assert abs(loss_ours - loss_ref) < 1e-12


def test_gradient_descent_matches_qiskit():
    reference = []
    result = GradientDescent(
        maxiter=30,
        learning_rate=0.01,
        tol=1e-7,
        perturbation=None,
        callback=lambda nfev, x, fx, step: reference.append((x.copy(), fx)),
    ).minimize(objective, THETA0)

    ours = []
    final = gradient_descent(
        objective,
        THETA0,
        maxiter=30,
        learning_rate=0.01,
        tol=1e-7,
        perturbation=None,
        end_iteration=lambda record: ours.append((record.theta, record.loss)),
    )
    assert len(ours) == len(reference) == result.nit
    for (theta_ours, loss_ours), (theta_ref, loss_ref) in zip(ours, reference):
        np.testing.assert_allclose(theta_ours, theta_ref, rtol=0, atol=1e-12)
        assert abs(loss_ours - loss_ref) < 1e-12
    np.testing.assert_allclose(final, result.x, atol=1e-12)


def test_adam_matches_qiskit():
    result = ADAM(maxiter=40, tol=1e-6, lr=0.01).minimize(objective, THETA0)
    records = []
    final = adam(
        objective,
        THETA0,
        maxiter=40,
        learning_rate=0.01,
        tol=1e-6,
        end_iteration=records.append,
    )
    np.testing.assert_allclose(final, result.x, rtol=0, atol=1e-10)
    assert len(records) == result.nfev  # Qiskit reports the step count as nfev
    # Recorded loss is the finite-difference centre value at the pre-update point.
    assert abs(records[0].loss - objective(THETA0)) < 1e-15


def test_adam_stops_on_tolerance():
    records = []
    adam(
        lambda theta: 0.0,
        THETA0,
        maxiter=50,
        learning_rate=0.01,
        tol=1e-6,
        end_iteration=records.append,
    )
    assert len(records) == 1


def test_hooks_called_once_per_iteration():
    begun = []
    spsa(
        objective,
        THETA0,
        maxiter=5,
        learning_rate=0.01,
        perturbation=0.05,
        rng=np.random.default_rng(0),
        begin_iteration=begun.append,
        end_iteration=lambda record: None,
    )
    assert begun == [1, 2, 3, 4, 5]
