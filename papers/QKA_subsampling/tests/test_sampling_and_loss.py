"""Sub-kernel samplers, SVC dual loss and query counting."""

from __future__ import annotations

import numpy as np
import pytest
from lib.circuits import Ansatz, FidelityKernel, ZZFeatureMap
from lib.kernel_training import (
    QueryCounter,
    SubkernelObjective,
    queries_symmetric,
    svc_dual_loss,
)
from lib.sampling import (
    FullKernelSampler,
    StratifiedCycledSampler,
    StratifiedEpochSampler,
    build_sampler,
)
from qiskit_machine_learning.utils.loss_functions import SVCLoss

LABELS = np.array([0] * 10 + [1] * 14)


def test_epoch_sampler_is_balanced_and_exhausts_each_class_before_reuse():
    sampler = StratifiedEpochSampler(LABELS, 4, np.random.default_rng(0))
    subsets = sampler.draw(5)  # 5 x 2 = 10 points of class 0: exactly one epoch
    for subset in subsets:
        assert subset.size == 4 and len(set(subset)) == 4
        assert np.sum(LABELS[subset] == 0) == 2
    class0 = np.concatenate([subset[LABELS[subset] == 0] for subset in subsets])
    assert sorted(class0) == list(range(10))


def test_epoch_sampler_subset_is_distinct_across_epoch_boundary():
    sampler = StratifiedEpochSampler(LABELS, 6, np.random.default_rng(1))
    for _ in range(40):
        (subset,) = sampler.draw(1)
        assert len(set(subset)) == 6


def test_cycled_sampler_repeats_its_batches():
    sampler = StratifiedCycledSampler(LABELS, 4, np.random.default_rng(2))
    first_cycle = sampler.draw(24 // 4)
    second_cycle = sampler.draw(24 // 4)
    for a, b in zip(first_cycle, second_cycle):
        np.testing.assert_array_equal(a, b)


def test_full_kernel_sampler_and_dispatch():
    assert isinstance(
        build_sampler("stratified_epoch", LABELS, 24, np.random.default_rng(0)),
        FullKernelSampler,
    )
    with pytest.raises(ValueError):
        build_sampler("stratified_epoch", LABELS, 5, np.random.default_rng(0))
    with pytest.raises(ValueError):
        FullKernelSampler(24).draw(2)


def test_svc_dual_loss_matches_qiskit_svcloss():
    rng = np.random.default_rng(3)
    kernel = FidelityKernel(ZZFeatureMap(2, reps=2), Ansatz("RA", 2, reps=3))
    features = rng.uniform(0, 2 * np.pi, (20, 2))
    labels = np.array([0, 1] * 10)
    theta = rng.uniform(-1, 1, kernel.num_parameters)
    matrix = kernel.matrix(kernel.prepare(features), theta)

    class PrecomputedKernel:
        def assign_training_parameters(self, values):
            pass

        def evaluate(self, data):
            return matrix

    reference = SVCLoss(C=1.0).evaluate(theta, PrecomputedKernel(), features, labels)
    assert abs(svc_dual_loss(matrix, labels, 1.0) - reference) < 1e-12


def test_query_counting_per_evaluation():
    counter = QueryCounter()
    counter.add([8, 8, 8, 8])
    assert counter.queries_offdiag == 4 * queries_symmetric(8) == 4 * 28
    assert counter.queries_square == 4 * 64
    assert counter.evaluations == 1


@pytest.mark.parametrize(
    "switching, expected_draws", [("per_iteration", 2), ("per_evaluation", 6)]
)
def test_switching_modes(switching, expected_draws):
    rng = np.random.default_rng(4)
    kernel = FidelityKernel(ZZFeatureMap(2, reps=2), Ansatz("HE", 2, reps=3))
    features = rng.uniform(0, 2 * np.pi, (24, 2))
    draws = []

    class CountingSampler(StratifiedEpochSampler):
        def draw(self, num_subkernels):
            draws.append(num_subkernels)
            return super().draw(num_subkernels)

    sampler = CountingSampler(LABELS, 4, np.random.default_rng(5))
    objective = SubkernelObjective(
        kernel, kernel.prepare(features), LABELS, sampler, 2, switching, 1.0
    )
    theta = np.zeros(kernel.num_parameters)
    for iteration in (1, 2):
        objective.begin_iteration(iteration)
        for _ in range(3):
            objective(theta)
    assert len(draws) == expected_draws
    assert objective.counter.evaluations == 6
    assert objective.counter.queries_offdiag == 6 * 2 * queries_symmetric(4)
