"""Datasets of the reproduction behind one interface.

- ``zz``: Havlicek ad hoc data from ``qiskit_machine_learning.datasets.ad_hoc_data``
  (2 features, gap 0.2), generated per seed. Paper: 96 train / 32 test.
- ``coset``: Coset LCE ``dataset_graph7.csv`` (14 features, labels +-1),
  random 96/32 split per seed as in the authors' ``train_test_split``.
- ``pcam``: ``substitute-data`` for BRACS. PatchCamelyon ResNet-18 embeddings
  (``lib/pcam_features.py``), class-balanced sample per seed, PCA to
  ``num_components`` fitted on the training sample only, then standardised
  with training statistics.

Data live under the shared data root (``--data-root`` or ``DATA_DIR``; the
runtime resolves it into ``cfg["data_root"]``), never inside the paper folder.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# Independent random streams derived from the run seed, so that changing k or s
# never changes the data split or theta_init of a seed.
DATA_STREAM = 0


@dataclass
class DatasetSplits:
    """Train/test arrays and the provenance recorded in ``run_status.json``."""

    train_features: np.ndarray
    train_labels: np.ndarray
    test_features: np.ndarray
    test_labels: np.ndarray
    info: dict = field(default_factory=dict)


def _data_root(cfg: dict) -> Path:
    if "data_root" not in cfg or cfg["data_root"] is None:
        raise KeyError(
            "cfg['data_root'] is required (set by the runtime, --data-root or DATA_DIR)"
        )
    return Path(cfg["data_root"])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_zz(dataset_cfg: dict, seed: int) -> DatasetSplits:
    """Ad hoc ZZ data, seeded through ``qiskit_machine_learning``'s globals."""
    from qiskit_machine_learning.datasets import ad_hoc_data
    from qiskit_machine_learning.utils import algorithm_globals

    algorithm_globals.random_seed = seed
    train_x, train_y, test_x, test_y = ad_hoc_data(
        training_size=int(dataset_cfg["train_per_class"]),
        test_size=int(dataset_cfg["test_per_class"]),
        n=int(dataset_cfg["num_features"]),
        gap=float(dataset_cfg["gap"]),
        one_hot=False,
    )
    return DatasetSplits(
        train_x,
        train_y.astype(int),
        test_x,
        test_y.astype(int),
        info={
            "name": "zz_ad_hoc",
            "splits": {"train": int(train_y.size), "test": int(test_y.size)},
            "preprocessing": "none (qiskit_machine_learning.datasets.ad_hoc_data, grid sampling, expectation labelling)",
            "subset": f"generated, seed={seed}, gap={dataset_cfg['gap']}",
        },
    )


def load_coset(dataset_cfg: dict, data_root: Path, seed: int) -> DatasetSplits:
    """Coset LCE CSV with a seeded random train/test split."""
    path = data_root / dataset_cfg["path"]
    if not path.is_file():
        raise FileNotFoundError(
            f"Coset data missing at {path}; see LOG.md 'Data Acquisition Log' for the download command"
        )
    digest = _sha256(path)
    if digest != dataset_cfg["expected_sha256"]:
        raise ValueError(
            f"{path} has SHA-256 {digest}, expected {dataset_cfg['expected_sha256']}"
        )
    table = pd.read_csv(path, sep=",", header=None).to_numpy()
    features, labels = table[:, :-1].astype(float), table[:, -1].astype(int)
    num_train, num_test = int(dataset_cfg["num_train"]), int(dataset_cfg["num_test"])
    if num_train + num_test > labels.size:
        raise ValueError(
            f"num_train + num_test exceeds the {labels.size} available rows"
        )
    order = np.random.default_rng([seed, DATA_STREAM]).permutation(labels.size)
    train_idx, test_idx = order[:num_train], order[num_train : num_train + num_test]
    return DatasetSplits(
        features[train_idx],
        labels[train_idx],
        features[test_idx],
        labels[test_idx],
        info={
            "name": "coset_lce_graph7",
            "splits": {"train": num_train, "test": num_test},
            "preprocessing": "none",
            "subset": f"random split of {labels.size} rows, seed={seed}, sha256={digest}",
        },
    )


def _balanced_sample(
    labels: np.ndarray, size: int, rng: np.random.Generator
) -> np.ndarray:
    classes = np.unique(labels)
    per_class = [size // 2, size - size // 2]
    chosen = []
    for label, count in zip(classes, per_class):
        pool = np.flatnonzero(labels == label)
        if pool.size < count:
            raise ValueError(f"class {label} has {pool.size} points, {count} requested")
        chosen.append(rng.choice(pool, size=count, replace=False))
    return rng.permutation(np.concatenate(chosen))


def load_pcam(dataset_cfg: dict, data_root: Path, seed: int) -> DatasetSplits:
    """PCam embeddings -> balanced sample -> train-fitted PCA -> standardise."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    path = data_root / dataset_cfg["features_path"]
    if not path.is_file():
        raise FileNotFoundError(
            f"PCam features missing at {path}. Build them with: "
            "python papers/QKA_subsampling/utils/extract_pcam_features.py"
        )
    cache = np.load(path)
    rng = np.random.default_rng([seed, DATA_STREAM])
    train_idx = _balanced_sample(
        cache["train_labels"], int(dataset_cfg["num_train"]), rng
    )
    test_idx = _balanced_sample(cache["test_labels"], int(dataset_cfg["num_test"]), rng)
    train_raw, test_raw = (
        cache["train_features"][train_idx],
        cache["test_features"][test_idx],
    )
    num_components = int(dataset_cfg["num_components"])
    pca = PCA(n_components=num_components, random_state=seed).fit(train_raw)
    scaler = StandardScaler().fit(pca.transform(train_raw))
    train_x = scaler.transform(pca.transform(train_raw))
    test_x = scaler.transform(pca.transform(test_raw))
    return DatasetSplits(
        train_x,
        cache["train_labels"][train_idx].astype(int),
        test_x,
        cache["test_labels"][test_idx].astype(int),
        info={
            "name": "pcam_substitute_for_bracs",
            "splits": {"train": int(train_idx.size), "test": int(test_idx.size)},
            "preprocessing": (
                f"{str(cache['extractor'])} embeddings -> PCA({num_components}) fitted on train sample "
                f"(explained variance {pca.explained_variance_ratio_.sum():.3f}) -> StandardScaler fitted on train"
            ),
            "subset": (
                f"balanced sample, seed={seed}; train from PCam valid split pool "
                f"({cache['train_labels'].size}), test from PCam test split pool ({cache['test_labels'].size})"
            ),
            "validity_label": "substitute-data",
        },
    )


def load_dataset(cfg: dict, seed: int) -> DatasetSplits:
    """Load the dataset named by ``cfg["dataset"]["name"]`` for one seed.

    Raises
    ------
    KeyError
        If a required config key is missing.
    ValueError
        If the dataset name is unknown or a checksum does not match.
    """
    dataset_cfg = cfg["dataset"]
    name = dataset_cfg["name"]
    if name == "zz":
        return load_zz(dataset_cfg, seed)
    if name == "coset":
        return load_coset(dataset_cfg, _data_root(cfg), seed)
    if name == "pcam":
        return load_pcam(dataset_cfg, _data_root(cfg), seed)
    raise ValueError(f"Unknown dataset {name!r}; expected zz, coset or pcam")


def build_dataloader(cfg: dict, split: str):
    """Return a full-batch ``torch`` DataLoader over one split.

    Kernel alignment needs the whole split at once, so the loader yields a
    single ``(features, labels)`` batch. The seed is ``cfg["seed"]``.
    """
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    splits = load_dataset(cfg, int(cfg["seed"]))
    features = splits.train_features if split == "train" else splits.test_features
    labels = splits.train_labels if split == "train" else splits.test_labels
    dataset = TensorDataset(torch.as_tensor(features), torch.as_tensor(labels))
    return DataLoader(dataset, batch_size=len(dataset), shuffle=False)
