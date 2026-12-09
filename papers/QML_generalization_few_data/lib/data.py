"""Synthetic data for the reproduction (Phase 2 specification D1-D3 in LOG.md).

The paper's data are themselves synthetic and were never released, so the
loaders regenerate them from the paper's model with explicit seeds:

- D1 (``qcnn_phase``): ground states of the generalized cluster Hamiltonian
  with 4 phase labels (:mod:`lib.hamiltonian`).
- D2/D3 (``compile``): input states (computational basis, Haar random, random
  MPS) and their images under the quantum Fourier transform.

The shared data root (``--data-root`` or the ``DATA_DIR`` environment
variable, resolved by the runtime into ``cfg["data_root"]``) holds the
Gil-Fuster et al. reference asset used to cross-check the phase labels and,
when ``cfg["data"]["ground_state_cache"]`` is true, the precomputed validation
and test ground states written by ``utils/build_ground_state_cache.py``. The
cache only stores what the loader would compute itself: the couplings are
re-sampled from the config's seed and must equal the cached ones.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, Dataset, TensorDataset

from .hamiltonian import ground_state, phase_labels, sample_couplings

logger = logging.getLogger(__name__)

PAPER_DATA_DIRNAME = "QML_generalization_few_data"
REFERENCE_LABEL_SUBDIR = (
    "gilfuster2023_zenodo_10277124/extracted/"
    "bpcarlos-understanding_QML_rethinking_gen-362c989/real_labels/8_qubits"
)
SPLITS = ("train", "validation", "test")
CACHED_SPLITS = ("validation", "test")
GROUND_STATE_CACHE_SUBDIR = "ground_states"


def reference_label_dir(data_root: str | Path) -> Path:
    """Directory with the plain-text labelled ``(J1, J2)`` reference test set."""
    return Path(data_root) / PAPER_DATA_DIRNAME / REFERENCE_LABEL_SUBDIR


def split_rng(seed: int, split: str, purpose: str = "data") -> np.random.Generator:
    """Independent, reproducible generator for a split and a purpose.

    Each ``(seed, split, purpose)`` triple maps to its own ``SeedSequence``
    stream, so changing one split's size never changes another split.
    """
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")
    words = [ord(character) for character in f"{split}:{purpose}"]
    return np.random.default_rng(np.random.SeedSequence([int(seed), *words]))


class ClusterPhaseDataset(Dataset):
    """Labelled ground states of the generalized cluster Hamiltonian.

    Parameters
    ----------
    n_qubits : int
        Chain length.
    j1, j2 : numpy.ndarray
        Couplings of each example.
    precompute : bool
        Compute all ground states at construction (training and validation)
        instead of on access (large test sets, generated chunk by chunk so
        they never sit in memory at once).
    compute_gap : bool
        Record ``E1 - E0`` per state (diagnostic for near-degenerate ground
        spaces); ``nan`` otherwise.

    Notes
    -----
    Items are ``(state, label, j1, j2, gap)`` with ``state`` a real float64
    tensor of length ``2**n_qubits`` in the big-endian basis order.
    """

    def __init__(
        self,
        n_qubits: int,
        j1: np.ndarray,
        j2: np.ndarray,
        *,
        precompute: bool,
        compute_gap: bool,
        cached_states: np.ndarray | None = None,
        cached_gaps: np.ndarray | None = None,
    ) -> None:
        self.n_qubits = int(n_qubits)
        self.compute_gap = bool(compute_gap)
        self.j1 = np.asarray(j1, dtype=float)
        self.j2 = np.asarray(j2, dtype=float)
        self.labels = phase_labels(self.j1, self.j2)
        self._states: list[torch.Tensor] | None = None
        self._gaps: list[float] | None = None
        self._cached_states = cached_states
        self._cached_gaps = cached_gaps
        if cached_states is not None:
            if precompute:
                raise ValueError("Cached ground states are read on access")
            if len(cached_states) != len(self.labels):
                raise ValueError("Cached states and couplings differ in length")
        if precompute:
            items = [self._compute(index) for index in range(len(self))]
            self._states = [item[0] for item in items]
            self._gaps = [item[1] for item in items]

    def __len__(self) -> int:
        return len(self.labels)

    def _compute(self, index: int) -> tuple[torch.Tensor, float]:
        state, _, gap = ground_state(
            self.n_qubits,
            float(self.j1[index]),
            float(self.j2[index]),
            compute_gap=self.compute_gap,
        )
        return torch.from_numpy(state), gap

    def __getitem__(self, index: int):
        if self._states is not None:
            state, gap = self._states[index], self._gaps[index]
        elif self._cached_states is not None:
            state = torch.from_numpy(np.array(self._cached_states[index]))
            gap = float(self._cached_gaps[index])
        else:
            state, gap = self._compute(index)
        return (
            state,
            int(self.labels[index]),
            float(self.j1[index]),
            float(self.j2[index]),
            float(gap),
        )

    def class_counts(self) -> list[int]:
        """Number of examples per phase index 0..3."""
        return np.bincount(self.labels, minlength=4).tolist()


def ground_state_cache_paths(
    data_root: str | Path, n_qubits: int, split: str, seed: int
) -> tuple[Path, Path]:
    """Paths of one cached split: ``(states .npy, metadata .npz)``.

    The cache is keyed by chain length, split and the split's fixed seed; a
    cache built for ``count`` points serves every request of at most
    ``count`` points because the coupling sampler is prefix-consistent.
    """
    if split not in CACHED_SPLITS:
        raise ValueError(f"Only {CACHED_SPLITS} splits are cached, got {split!r}")
    directory = Path(data_root) / PAPER_DATA_DIRNAME / GROUND_STATE_CACHE_SUBDIR
    stem = f"n{int(n_qubits)}_{split}_seed{int(seed)}"
    return directory / f"{stem}_states.npy", directory / f"{stem}_meta.npz"


def split_couplings(cfg: dict, split: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Couplings ``(J1, J2)`` and boundary margin of one split.

    The training split is drawn from ``cfg["seed"]`` (one training set per
    run seed) with the boundary margin; validation and test use fixed seeds
    and no margin, so every run is scored on the same points.
    """
    data_cfg = cfg["data"]
    if split == "train":
        rng = split_rng(cfg["seed"], split)
        count = int(data_cfg["n_train"])
        margin = float(data_cfg["boundary_margin"])
    elif split == "validation":
        rng = split_rng(data_cfg["validation_seed"], split)
        count = int(data_cfg["n_validation"])
        margin = 0.0
    elif split == "test":
        rng = split_rng(data_cfg["test_seed"], split)
        count = int(data_cfg["n_test"])
        margin = 0.0
    else:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")
    j1, j2 = sample_couplings(rng, count, boundary_margin=margin)
    return j1, j2, margin


def _load_cached_split(
    cfg: dict, split: str, j1: np.ndarray, j2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    data_cfg = cfg["data"]
    seed = (
        data_cfg["validation_seed"] if split == "validation" else data_cfg["test_seed"]
    )
    states_path, meta_path = ground_state_cache_paths(
        cfg["data_root"], data_cfg["n_qubits"], split, seed
    )
    if not states_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"Ground-state cache missing: {states_path}. Build it with "
            "`python utils/build_ground_state_cache.py --config <config> "
            f"--split {split}` from the paper folder, or set "
            "data.ground_state_cache to false."
        )
    meta = np.load(meta_path)
    count = len(j1)
    if len(meta["j1"]) < count:
        raise ValueError(
            f"Cache {states_path.name} holds {len(meta['j1'])} points, "
            f"{count} requested"
        )
    if not (
        np.array_equal(meta["j1"][:count], j1)
        and np.array_equal(meta["j2"][:count], j2)
    ):
        raise ValueError(f"Cached couplings in {meta_path.name} differ from the config")
    if bool(data_cfg["compute_gap"]) and not bool(meta["compute_gap"]):
        raise ValueError(f"Cache {meta_path.name} was built without spectral gaps")
    states = np.load(states_path, mmap_mode="r")
    return states[:count], np.asarray(meta["gap"][:count])


def build_cluster_dataset(cfg: dict, split: str) -> ClusterPhaseDataset:
    """Construct one split of the phase-recognition data (spec D1).

    Required keys in ``cfg["data"]``: ``n_qubits``, ``n_train``,
    ``n_validation``, ``n_test``, ``boundary_margin``, ``validation_seed``,
    ``test_seed``, ``compute_gap``, ``precompute_test``,
    ``ground_state_cache``. Couplings come from :func:`split_couplings`.
    With ``ground_state_cache`` the validation and test states are read from
    the cache (memory-mapped) instead of being diagonalized again.
    """
    data_cfg = cfg["data"]
    n_qubits = int(data_cfg["n_qubits"])
    j1, j2, margin = split_couplings(cfg, split)
    use_cache = bool(data_cfg["ground_state_cache"]) and split in CACHED_SPLITS
    cached_states = cached_gaps = None
    if use_cache:
        cached_states, cached_gaps = _load_cached_split(cfg, split, j1, j2)
        precompute = False
    else:
        precompute = split != "test" or bool(data_cfg["precompute_test"])
    dataset = ClusterPhaseDataset(
        n_qubits,
        j1,
        j2,
        precompute=precompute,
        compute_gap=bool(data_cfg["compute_gap"]),
        cached_states=cached_states,
        cached_gaps=cached_gaps,
    )
    logger.info(
        "DATA_SPLIT_BUILT | split=%s | n_qubits=%d | size=%d | margin=%.3f | "
        "class_counts=%s | precomputed=%s | cached=%s",
        split,
        n_qubits,
        len(dataset),
        margin,
        dataset.class_counts(),
        precompute,
        use_cache,
    )
    return dataset


def qft_apply(states: torch.Tensor) -> torch.Tensor:
    """Apply the n-qubit QFT ``U[j, k] = exp(2 pi i j k / 2**n) / sqrt(2**n)``.

    Parameters
    ----------
    states : torch.Tensor
        Complex flat states ``(batch, 2**n)``, big-endian basis index.

    Returns
    -------
    torch.Tensor
        ``U @ state`` for each row, computed with an FFT.
    """
    # The orthonormal inverse DFT is exactly sum_k exp(+2 pi i j k / N) x_k / sqrt(N).
    return torch.fft.ifft(states, dim=-1, norm="ortho")


def random_mps_states(
    rng: np.random.Generator, n_qubits: int, count: int, bond_dimension: int
) -> np.ndarray:
    """Random open-boundary MPS contracted to normalized statevectors (spec D3).

    Site tensors have i.i.d. complex Gaussian entries; the bond dimension
    between sites ``k`` and ``k+1`` is ``min(bond_dimension, 2**(k+1),
    2**(n-k-1))``, so every cut has Schmidt rank at most ``bond_dimension``.
    """
    states = np.empty((count, 2**n_qubits), dtype=np.complex128)
    bonds = [1]
    for cut in range(1, n_qubits):
        bonds.append(min(bond_dimension, 2**cut, 2 ** (n_qubits - cut)))
    bonds.append(1)
    for index in range(count):
        contracted = np.ones((1, 1), dtype=np.complex128)
        for site in range(n_qubits):
            shape = (bonds[site], 2, bonds[site + 1])
            tensor = rng.normal(size=shape) + 1j * rng.normal(size=shape)
            contracted = np.tensordot(contracted, tensor, axes=([1], [0]))
            contracted = contracted.reshape(-1, bonds[site + 1])
        vector = contracted.reshape(-1)
        states[index] = vector / np.linalg.norm(vector)
    return states


def compiling_input_states(
    rng: np.random.Generator,
    distribution: str,
    n_qubits: int,
    count: int,
    *,
    bond_dimension: int | None = None,
) -> torch.Tensor:
    """Draw compiling input states from one of the paper's distributions (D2/D3).

    Parameters
    ----------
    rng : numpy.random.Generator
        Random generator.
    distribution : {"computational_basis", "haar", "random_mps"}
        Data-generating distribution.
    n_qubits : int
        Number of qubits.
    count : int
        Number of states.
    bond_dimension : int | None
        Required for ``random_mps``. Default value is None.

    Returns
    -------
    torch.Tensor
        Complex128 tensor ``(count, 2**n_qubits)``.
    """
    dimension = 2**n_qubits
    if distribution == "computational_basis":
        if count > dimension:
            raise ValueError(
                f"Cannot draw {count} distinct basis states of {dimension}"
            )
        indices = rng.choice(dimension, size=count, replace=False)
        states = np.zeros((count, dimension), dtype=np.complex128)
        states[np.arange(count), indices] = 1.0
    elif distribution == "haar":
        states = rng.normal(size=(count, dimension)) + 1j * rng.normal(
            size=(count, dimension)
        )
        states /= np.linalg.norm(states, axis=1, keepdims=True)
    elif distribution == "random_mps":
        if bond_dimension is None:
            raise ValueError("random_mps needs bond_dimension")
        states = random_mps_states(rng, n_qubits, count, int(bond_dimension))
    else:
        raise ValueError(
            f"Unknown distribution {distribution!r}; expected computational_basis, "
            "haar or random_mps"
        )
    return torch.from_numpy(states)


def build_compiling_dataset(cfg: dict, split: str) -> TensorDataset:
    """Input/target state pairs ``(psi_i, U_QFT psi_i)`` for one split.

    Required keys in ``cfg["data"]``: ``n_qubits``, ``n_train``, ``n_test``,
    ``train_distribution``, ``test_distribution``, ``test_seed``; plus
    ``train_bond_dimension`` / ``test_bond_dimension`` for ``random_mps``.
    """
    data_cfg = cfg["data"]
    n_qubits = int(data_cfg["n_qubits"])
    if split == "train":
        rng = split_rng(cfg["seed"], split)
        count = int(data_cfg["n_train"])
        distribution = data_cfg["train_distribution"]
        bond_dimension = data_cfg.get("train_bond_dimension")
    elif split == "test":
        rng = split_rng(data_cfg["test_seed"], split)
        count = int(data_cfg["n_test"])
        distribution = data_cfg["test_distribution"]
        bond_dimension = data_cfg.get("test_bond_dimension")
    else:
        raise ValueError(f"Compiling data has splits 'train' and 'test', got {split!r}")
    inputs = compiling_input_states(
        rng, distribution, n_qubits, count, bond_dimension=bond_dimension
    )
    targets = qft_apply(inputs)
    logger.info(
        "DATA_SPLIT_BUILT | split=%s | n_qubits=%d | size=%d | distribution=%s | "
        "bond_dimension=%s",
        split,
        n_qubits,
        count,
        distribution,
        bond_dimension,
    )
    return TensorDataset(inputs, targets)


def _single_threaded_worker(worker_id: int) -> None:
    """Pin each loader worker to one BLAS / torch thread.

    Without this, every worker's Lanczos solve spawns one thread per core and
    8 workers run slower than a single process (measured in Phase 2).
    """
    torch.set_num_threads(1)
    threadpool_limits(limits=1)


def build_dataloader(cfg: dict, split: str) -> DataLoader:
    """Single entry point for every experiment's data.

    Parameters
    ----------
    cfg : dict
        Resolved configuration; ``cfg["experiment"]["name"]`` selects the
        phase data (``qcnn_phase`` and its classical baseline
        ``observable_baseline``) or ``compile``.
    split : str
        ``train``, ``validation`` (phase data only) or ``test``.

    Returns
    -------
    torch.utils.data.DataLoader
        Phase data yields ``(states, labels, j1, j2, gaps)``; compiling data
        yields ``(inputs, targets)``. Training loaders return the whole
        training set as one batch; evaluation loaders use
        ``cfg["data"]["eval_batch_size"]`` so large test sets are generated
        and scored chunk by chunk, by ``cfg["data"]["loader_workers"]``
        worker processes when the states are computed on access.
    """
    experiment = cfg["experiment"]["name"]
    if experiment in ("qcnn_phase", "observable_baseline"):
        dataset = build_cluster_dataset(cfg, split)
    elif experiment == "compile":
        dataset = build_compiling_dataset(cfg, split)
    else:
        raise ValueError(f"No data defined for experiment {experiment!r}")
    if split == "train":
        batch_size = len(dataset)
    else:
        batch_size = int(cfg["data"]["eval_batch_size"])
    lazy = (
        isinstance(dataset, ClusterPhaseDataset)
        and dataset._states is None
        and dataset._cached_states is None
    )
    workers = int(cfg["data"]["loader_workers"]) if lazy else 0
    return DataLoader(
        dataset,
        batch_size=max(1, batch_size),
        shuffle=False,
        num_workers=workers,
        worker_init_fn=_single_threaded_worker if workers > 0 else None,
    )


def expected_qft_matrix(n_qubits: int) -> torch.Tensor:
    """Dense QFT matrix (tests and small-n Frobenius checks only)."""
    dimension = 2**n_qubits
    indices = torch.arange(dimension, dtype=torch.float64)
    phases = 2 * math.pi * torch.outer(indices, indices) / dimension
    return torch.polar(torch.ones_like(phases), phases) / math.sqrt(dimension)
