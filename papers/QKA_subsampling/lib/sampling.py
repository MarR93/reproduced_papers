"""Sub-kernel samplers: which ``k`` training points form each sub-kernel.

Paper (Sec. 2): each new subset "is composed of previously unselected points
until the entire dataset is exhausted, at which point previously selected
points may be used again". Both samplers here are class-stratified (``k/2``
points per class): a single-class subset makes the SVC dual undefined, and the
authors' code (``DataBatcher.balanced_batches``) is balanced too. The
stratification is a documented deviation from the paper's plain random draw.

- ``stratified_epoch`` (default, paper text): per-class without-replacement
  queues that are refilled with a fresh permutation once exhausted.
- ``stratified_cycled`` (authors' IEEE2024 code): ``m // k`` balanced batches
  drawn once (each by an independent shuffle per class) and cycled in order.
"""

from __future__ import annotations

import numpy as np


class FullKernelSampler:
    """Full-kernel training: every evaluation uses all ``m`` points."""

    def __init__(self, num_points: int):
        self._indices = np.arange(num_points)

    def draw(self, num_subkernels: int) -> list[np.ndarray]:
        if num_subkernels != 1:
            raise ValueError("full-kernel training requires num_subkernels = 1")
        return [self._indices]


class StratifiedEpochSampler:
    """Class-balanced sub-kernels drawn without replacement per class epoch.

    Parameters
    ----------
    labels : numpy.ndarray
        Binary training labels.
    subkernel_size : int
        ``k``; must be even so each class contributes ``k/2`` points.
    rng : numpy.random.Generator
        Source of the permutations.
    """

    def __init__(
        self, labels: np.ndarray, subkernel_size: int, rng: np.random.Generator
    ):
        classes = np.unique(labels)
        if classes.size != 2:
            raise ValueError(f"expected binary labels, got classes {classes}")
        if subkernel_size % 2:
            raise ValueError(f"subkernel_size must be even, got {subkernel_size}")
        self._per_class = subkernel_size // 2
        self._pools = [np.flatnonzero(labels == label) for label in classes]
        for pool in self._pools:
            if pool.size < self._per_class:
                raise ValueError(
                    f"class with {pool.size} points cannot supply {self._per_class} per sub-kernel"
                )
        self._rng = rng
        self._queues = [rng.permutation(pool) for pool in self._pools]

    def _take(self, class_index: int) -> np.ndarray:
        queue = self._queues[class_index]
        if queue.size >= self._per_class:
            taken, self._queues[class_index] = (
                queue[: self._per_class],
                queue[self._per_class :],
            )
            return taken
        # Epoch exhausted: use the leftovers, then refill from a fresh
        # permutation that excludes them so the subset stays distinct.
        refill = self._rng.permutation(np.setdiff1d(self._pools[class_index], queue))
        needed = self._per_class - queue.size
        taken = np.concatenate([queue, refill[:needed]])
        self._queues[class_index] = refill[needed:]
        return taken

    def draw(self, num_subkernels: int) -> list[np.ndarray]:
        return [
            np.concatenate([self._take(0), self._take(1)])
            for _ in range(num_subkernels)
        ]


class StratifiedCycledSampler:
    """Authors' code: ``m // k`` balanced batches built once, then cycled."""

    def __init__(
        self, labels: np.ndarray, subkernel_size: int, rng: np.random.Generator
    ):
        classes = np.unique(labels)
        if classes.size != 2 or subkernel_size % 2:
            raise ValueError("requires binary labels and an even subkernel_size")
        per_class = subkernel_size // 2
        pools = [np.flatnonzero(labels == label) for label in classes]
        self._batches = [
            np.concatenate([rng.permutation(pool)[:per_class] for pool in pools])
            for _ in range(labels.size // subkernel_size)
        ]
        if not self._batches:
            raise ValueError("subkernel_size larger than the training set")
        self._cursor = 0

    def draw(self, num_subkernels: int) -> list[np.ndarray]:
        subsets = []
        for _ in range(num_subkernels):
            subsets.append(self._batches[self._cursor % len(self._batches)])
            self._cursor += 1
        return subsets


def build_sampler(
    name: str, labels: np.ndarray, subkernel_size: int, rng: np.random.Generator
):
    """Return the sampler for ``k = subkernel_size`` (full kernel when ``k = m``)."""
    if subkernel_size == labels.size:
        return FullKernelSampler(labels.size)
    if subkernel_size > labels.size:
        raise ValueError(f"subkernel_size {subkernel_size} exceeds m = {labels.size}")
    if name == "stratified_epoch":
        return StratifiedEpochSampler(labels, subkernel_size, rng)
    if name == "stratified_cycled":
        return StratifiedCycledSampler(labels, subkernel_size, rng)
    raise ValueError(f"Unknown sampler {name!r}")
