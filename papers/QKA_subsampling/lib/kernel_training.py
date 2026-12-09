"""Quantum kernel alignment with full or sub-sampled kernels (paper Sec. 2).

The loss is Qiskit's ``SVCLoss`` (paper Eq. 4): fit an SVC on the
precomputed kernel and return the optimal dual objective

    L = sum_i a_i - 1/2 sum_{ij} a_i a_j y_i y_j K_ij,

which QKA minimises. With sub-sampling, ``s`` sub-kernels of ``k`` points are
evaluated and their losses averaged (paper: "taking multiple sub-samples and
averaging them in each step").

Query convention (Q-QUERY in LOG.md; the paper does not define one): a
symmetric k x k fidelity kernel with unit diagonal needs ``k(k-1)/2`` circuits
(primary), or ``k**2`` if every entry is run (secondary). Both are counted for
every loss evaluation the optimiser makes.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from sklearn.svm import SVC

from .optimizers import IterationRecord, adam, gradient_descent, spsa
from .sampling import build_sampler

logger = logging.getLogger(__name__)


def svc_dual_loss(kernel: np.ndarray, labels: np.ndarray, svc_c: float) -> float:
    """Qiskit ``SVCLoss.evaluate`` on a precomputed kernel matrix."""
    svc = SVC(kernel="precomputed", C=svc_c)
    svc.fit(kernel, labels)
    dual = svc.dual_coef_[0]
    support = svc.support_
    support_kernel = kernel[np.ix_(support, support)]
    return float(np.sum(np.abs(dual)) - 0.5 * (dual @ support_kernel @ dual))


def queries_symmetric(subkernel_size: int) -> int:
    return subkernel_size * (subkernel_size - 1) // 2


@dataclass
class QueryCounter:
    """Running totals of loss evaluations and circuit queries."""

    evaluations: int = 0
    queries_offdiag: int = 0
    queries_square: int = 0

    def add(self, subset_sizes: list[int]) -> None:
        self.evaluations += 1
        self.queries_offdiag += sum(queries_symmetric(size) for size in subset_sizes)
        self.queries_square += sum(size * size for size in subset_sizes)


class SubkernelObjective:
    """Callable loss ``theta -> mean_s L(K_s(theta))`` with query counting.

    Parameters
    ----------
    kernel : lib.circuits.FidelityKernel
        Trainable kernel.
    prepared_train : numpy.ndarray
        Output of ``kernel.prepare`` for all ``m`` training points.
    labels : numpy.ndarray
        Training labels.
    sampler : object
        Sampler with ``draw(num_subkernels) -> list[np.ndarray]``.
    num_subkernels : int
        ``s``.
    switching : str
        ``"per_iteration"`` (paper text: subsets fixed within an optimiser
        iteration) or ``"per_evaluation"`` (authors' code: every loss
        evaluation consumes new subsets).
    svc_c : float
        SVC soft-margin constant inside the loss.
    """

    def __init__(
        self, kernel, prepared_train, labels, sampler, num_subkernels, switching, svc_c
    ):
        if switching not in ("per_iteration", "per_evaluation"):
            raise ValueError(f"Unknown switching mode {switching!r}")
        self.kernel = kernel
        self.prepared_train = prepared_train
        self.labels = labels
        self.sampler = sampler
        self.num_subkernels = num_subkernels
        self.switching = switching
        self.svc_c = svc_c
        self.counter = QueryCounter()
        self._subsets: list[np.ndarray] | None = None

    def begin_iteration(self, iteration: int) -> None:
        if self.switching == "per_iteration":
            self._subsets = self.sampler.draw(self.num_subkernels)

    def __call__(self, theta: np.ndarray) -> float:
        if self.switching == "per_evaluation" or self._subsets is None:
            self._subsets = self.sampler.draw(self.num_subkernels)
        losses = []
        for subset in self._subsets:
            sub_kernel = self.kernel.matrix(self.prepared_train[subset], theta)
            losses.append(svc_dual_loss(sub_kernel, self.labels[subset], self.svc_c))
        self.counter.add([subset.size for subset in self._subsets])
        return float(np.mean(losses))


@dataclass
class TrainingResult:
    """Trajectory and stopping point of one QKA training run."""

    theta_init: np.ndarray
    theta_final: np.ndarray
    iterations: list[dict] = field(default_factory=list)
    thetas: list[np.ndarray] = field(default_factory=list)
    stop_index: int = -1
    total_evaluations: int = 0
    total_queries_offdiag: int = 0
    total_queries_square: int = 0
    wall_time_seconds: float = 0.0

    @property
    def theta_stop(self) -> np.ndarray:
        return self.thetas[self.stop_index]

    @property
    def stop_record(self) -> dict:
        return self.iterations[self.stop_index]


def run_optimizer(
    name: str,
    objective: SubkernelObjective,
    theta0: np.ndarray,
    options: dict,
    rng: np.random.Generator,
    end_iteration: Callable[[IterationRecord], None],
) -> np.ndarray:
    """Dispatch to SPSA, ADAM or GD with the paper's App. A settings."""
    if name == "SPSA":
        return spsa(
            objective,
            theta0,
            maxiter=int(options["maxiter"]),
            learning_rate=float(options["learning_rate"]),
            perturbation=float(options["perturbation"]),
            rng=rng,
            begin_iteration=objective.begin_iteration,
            end_iteration=end_iteration,
        )
    if name == "ADAM":
        return adam(
            objective,
            theta0,
            maxiter=int(options["maxiter"]),
            learning_rate=float(options["learning_rate"]),
            tol=float(options["tol"]),
            eps=float(options["finite_difference_eps"]),
            begin_iteration=objective.begin_iteration,
            end_iteration=end_iteration,
        )
    if name == "GD":
        perturbation = options["perturbation"]
        return gradient_descent(
            objective,
            theta0,
            maxiter=int(options["maxiter"]),
            learning_rate=float(options["learning_rate"]),
            tol=float(options["tol"]),
            perturbation=None if perturbation is None else float(perturbation),
            begin_iteration=objective.begin_iteration,
            end_iteration=end_iteration,
        )
    raise ValueError(f"Unknown optimizer {name!r}; expected SPSA, ADAM or GD")


def train_kernel(
    kernel,
    prepared_train: np.ndarray,
    labels: np.ndarray,
    theta0: np.ndarray,
    *,
    subkernel_size: int,
    num_subkernels: int,
    sampler_name: str,
    switching: str,
    svc_c: float,
    optimizer_name: str,
    optimizer_options: dict,
    sampler_rng: np.random.Generator,
    optimizer_rng: np.random.Generator,
) -> TrainingResult:
    """Train ``theta`` and apply the paper's lowest-recorded-loss stopping rule.

    The stopping iteration is the first iteration with the lowest recorded
    loss (paper Sec. 3.1.1); queries are counted up to and including it. The
    final iterate is kept as a control (Q-STOP).
    """
    sampler = build_sampler(sampler_name, labels, subkernel_size, sampler_rng)
    objective = SubkernelObjective(
        kernel, prepared_train, labels, sampler, num_subkernels, switching, svc_c
    )
    result = TrainingResult(theta_init=theta0.copy(), theta_final=theta0.copy())
    started = time.perf_counter()

    def end_iteration(record: IterationRecord) -> None:
        entry = {
            "iteration": record.iteration,
            "loss": record.loss,
            "step_norm": record.step_norm,
            "cumulative_evaluations": objective.counter.evaluations,
            "cumulative_queries_offdiag": objective.counter.queries_offdiag,
            "cumulative_queries_square": objective.counter.queries_square,
            "elapsed_seconds": time.perf_counter() - started,
        }
        result.iterations.append(entry)
        result.thetas.append(record.theta)
        logger.info(
            "TRAIN_ITERATION_COMPLETED | iteration=%d/%d | loss=%.6f | step_norm=%.3e "
            "| evaluations=%d | queries_offdiag=%d",
            record.iteration,
            int(optimizer_options["maxiter"]),
            record.loss,
            record.step_norm,
            objective.counter.evaluations,
            objective.counter.queries_offdiag,
        )

    result.theta_final = run_optimizer(
        optimizer_name,
        objective,
        theta0.copy(),
        optimizer_options,
        optimizer_rng,
        end_iteration,
    )
    if not result.iterations:
        raise RuntimeError("optimizer finished without completing an iteration")
    losses = np.array([entry["loss"] for entry in result.iterations])
    result.stop_index = int(np.argmin(losses))
    result.total_evaluations = objective.counter.evaluations
    result.total_queries_offdiag = objective.counter.queries_offdiag
    result.total_queries_square = objective.counter.queries_square
    result.wall_time_seconds = time.perf_counter() - started
    return result
