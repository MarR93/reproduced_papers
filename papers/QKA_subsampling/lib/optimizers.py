"""SPSA, ADAM and gradient descent with the update rules of ``qiskit_algorithms``.

The paper trains with Qiskit's ``SPSA``, ``ADAM`` and ``GradientDescent``
(App. A). These re-implementations follow ``qiskit_algorithms`` 0.4 line by
line, adding two hooks the Qiskit classes do not expose:

- ``begin_iteration(iteration)`` is called before the first loss evaluation of
  each optimiser iteration, so the sub-kernel sampler can draw new subsets once
  per iteration (paper text) instead of once per evaluation (authors' code);
- ``end_iteration(record)`` receives the parameters and loss that the authors
  record for the "lowest loss" stopping rule.

``tests/test_optimizers.py`` checks that, on a deterministic objective, each
optimiser follows the same trajectory as its Qiskit counterpart.

Recorded points per optimiser, as in the authors' Qiskit setup:

- SPSA: Qiskit's callback evaluates the loss at the updated point, so each
  iteration costs 3 evaluations (``x + c*delta``, ``x - c*delta``, ``x_next``).
- GradientDescent: forward finite differences (``p + 1`` evaluations) plus the
  callback evaluation at the updated point; Qiskit's ``minimize`` evaluates the
  final point once more for the result.
- ADAM: forward finite differences with step ``eps`` (Qiskit default 1e-10)
  and no callback; the recorded loss is the finite-difference centre value at
  the pre-update point. Qiskit evaluates the final point once more.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass
class IterationRecord:
    """State reported at the end of one optimiser iteration.

    Attributes
    ----------
    iteration : int
        1-based iteration index.
    theta : numpy.ndarray
        Parameters the recorded loss belongs to.
    loss : float
        Recorded loss (the value the paper's lowest-loss rule compares).
    step_norm : float
        Norm of the parameter update applied in this iteration.
    """

    iteration: int
    theta: np.ndarray
    loss: float
    step_norm: float


def _noop_begin(iteration: int) -> None:
    return None


def forward_difference_gradient(
    objective: Callable[[np.ndarray], float], center: np.ndarray, epsilon: float
) -> tuple[np.ndarray, float]:
    """Qiskit's ``Optimizer.gradient_num_diff`` (forward differences).

    Returns
    -------
    tuple of (numpy.ndarray, float)
        Gradient estimate and the loss at ``center``.
    """
    center_value = objective(center)
    gradient = np.empty(center.size)
    for index in range(center.size):
        shifted = center.copy()
        shifted[index] += epsilon
        gradient[index] = (objective(shifted) - center_value) / epsilon
    return gradient, center_value


def spsa(
    objective: Callable[[np.ndarray], float],
    theta0: np.ndarray,
    *,
    maxiter: int,
    learning_rate: float,
    perturbation: float,
    rng: np.random.Generator,
    begin_iteration: Callable[[int], None] = _noop_begin,
    end_iteration: Callable[[IterationRecord], None],
) -> np.ndarray:
    """First-order SPSA with constant learning rate and perturbation.

    Matches ``qiskit_algorithms.optimizers.SPSA(maxiter, learning_rate,
    perturbation, callback=...)`` with one resampling, no blocking, no second
    order, no trust region. The Bernoulli directions are drawn exactly as
    Qiskit's ``bernoulli_perturbation`` (``1 - 2 * rng.binomial(1, 0.5)``).

    Returns
    -------
    numpy.ndarray
        Final parameters (Qiskit's ``result.x``).
    """
    theta = np.asarray(theta0, dtype=float).copy()
    for iteration in range(1, maxiter + 1):
        begin_iteration(iteration)
        delta = 1 - 2 * rng.binomial(1, 0.5, size=theta.size)
        loss_plus = objective(theta + perturbation * delta)
        loss_minus = objective(theta - perturbation * delta)
        gradient = (loss_plus - loss_minus) / (2 * perturbation) * delta
        update = learning_rate * gradient
        theta_next = theta - update
        loss_next = objective(theta_next)
        end_iteration(
            IterationRecord(
                iteration,
                theta_next.copy(),
                float(loss_next),
                float(np.linalg.norm(update)),
            )
        )
        theta = theta_next
    return theta


def gradient_descent(
    objective: Callable[[np.ndarray], float],
    theta0: np.ndarray,
    *,
    maxiter: int,
    learning_rate: float,
    tol: float,
    perturbation: float | None,
    begin_iteration: Callable[[int], None] = _noop_begin,
    end_iteration: Callable[[IterationRecord], None],
    evaluate_final: bool = True,
) -> np.ndarray:
    """Qiskit ``GradientDescent`` with finite differences and a callback.

    Continues while the previous gradient norm exceeds ``tol`` and fewer than
    ``maxiter`` steps were taken. ``perturbation=None`` uses Qiskit's 0.01.
    """
    epsilon = 0.01 if perturbation is None else perturbation
    theta = np.asarray(theta0, dtype=float).copy()
    gradient_norm = None
    iteration = 0
    while (gradient_norm is None or gradient_norm > tol) and iteration < maxiter:
        iteration += 1
        begin_iteration(iteration)
        gradient, _ = forward_difference_gradient(objective, theta, epsilon)
        theta = theta - learning_rate * gradient
        gradient_norm = float(np.linalg.norm(gradient))
        loss_after = objective(theta)
        end_iteration(
            IterationRecord(
                iteration,
                theta.copy(),
                float(loss_after),
                learning_rate * gradient_norm,
            )
        )
    if evaluate_final:
        objective(theta)
    return theta


def adam(
    objective: Callable[[np.ndarray], float],
    theta0: np.ndarray,
    *,
    maxiter: int,
    learning_rate: float,
    tol: float,
    eps: float = 1e-10,
    beta_1: float = 0.9,
    beta_2: float = 0.99,
    noise_factor: float = 1e-8,
    begin_iteration: Callable[[int], None] = _noop_begin,
    end_iteration: Callable[[IterationRecord], None],
    evaluate_final: bool = True,
) -> np.ndarray:
    """Qiskit ``ADAM`` (``amsgrad=False``) with finite-difference gradients.

    Stops when ``||theta_new - theta|| < tol`` or after ``maxiter`` updates.
    """
    params = np.asarray(theta0, dtype=float).copy()
    first_moment = np.zeros(params.size)
    second_moment = np.zeros(params.size)
    params_new = params
    step = 0
    while step < maxiter:
        begin_iteration(step + 1)
        gradient, center_value = forward_difference_gradient(objective, params, eps)
        step += 1
        first_moment = beta_1 * first_moment + (1 - beta_1) * gradient
        second_moment = beta_2 * second_moment + (1 - beta_2) * gradient * gradient
        effective_lr = learning_rate * np.sqrt(1 - beta_2**step) / (1 - beta_1**step)
        params_new = params - effective_lr * first_moment / (
            np.sqrt(second_moment) + noise_factor
        )
        step_norm = float(np.linalg.norm(params - params_new))
        end_iteration(
            IterationRecord(step, params.copy(), float(center_value), step_norm)
        )
        if step_norm < tol:
            break
        params = params_new
    if evaluate_final:
        objective(params_new)
    return params_new
