"""PatchCamelyon embeddings: the ``substitute-data`` stand-in for BRACS GNN features.

The paper feeds 10-dimensional HACT-Net (GNN) features of BRACS regions to a
10-qubit IQP kernel. Those features were never released (BRACS-DATA in
LOG.md), so this module embeds PCam H&E patches with a frozen ImageNet
ResNet-18 (512-d global-average-pooled features). ``lib/data.py`` then reduces
them to 10 dimensions with a PCA fitted on each seed's training sample only.

Pools are fixed once (seed ``pool_seed``) and cached as ``.npz``:

- train pool: class-balanced draw from the PCam *valid* split;
- test pool: class-balanced draw from the PCam *test* split.

The two PCam splits come from disjoint whole-slide images, so no slide is in
both pools.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

PCAM_FILES = {
    "train": (
        "camelyonpatch_level_2_split_valid_x.h5",
        "camelyonpatch_level_2_split_valid_y.h5",
    ),
    "test": (
        "camelyonpatch_level_2_split_test_x.h5",
        "camelyonpatch_level_2_split_test_y.h5",
    ),
}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
EXTRACTOR_NAME = "torchvision resnet18 IMAGENET1K_V1, fc removed (512-d avgpool)"


def _read_labels(path: Path) -> np.ndarray:
    import h5py

    with h5py.File(path, "r") as handle:
        return handle["y"][:].reshape(-1).astype(np.int64)


def _balanced_indices(
    labels: np.ndarray, size: int, rng: np.random.Generator
) -> np.ndarray:
    chosen = []
    for label in (0, 1):
        pool = np.flatnonzero(labels == label)
        chosen.append(rng.choice(pool, size=size // 2, replace=False))
    return np.sort(np.concatenate(chosen))


def _embed(
    images_path: Path, indices: np.ndarray, model, device, batch_size: int
) -> np.ndarray:
    import h5py
    import torch

    features = []
    with h5py.File(images_path, "r") as handle, torch.no_grad():
        images = handle["x"]
        for start in range(0, indices.size, batch_size):
            batch_idx = indices[start : start + batch_size]
            batch = images[batch_idx].astype(np.float32) / 255.0  # (B, 96, 96, 3)
            batch = (batch - IMAGENET_MEAN) / IMAGENET_STD
            tensor = torch.from_numpy(batch.transpose(0, 3, 1, 2)).to(device)
            features.append(model(tensor).cpu().numpy())
            logger.info(
                "PCAM_EMBED_BATCH | file=%s | done=%d/%d",
                images_path.name,
                start + batch_idx.size,
                indices.size,
            )
    return np.concatenate(features).astype(np.float32)


def extract_pcam_features(
    pcam_dir: Path,
    output_path: Path,
    *,
    train_pool_size: int,
    test_pool_size: int,
    pool_seed: int,
    device: str,
    batch_size: int,
) -> dict:
    """Embed balanced PCam pools and save them to ``output_path`` (.npz).

    Parameters
    ----------
    pcam_dir : pathlib.Path
        Folder with the decompressed PCam ``valid`` and ``test`` ``.h5`` files.
    output_path : pathlib.Path
        Destination ``.npz``; a ``.json`` sidecar records provenance.
    train_pool_size, test_pool_size : int
        Number of patches embedded from the valid and test splits.
    pool_seed : int
        Seed of the balanced pool draw.
    device : str
        Torch device for the ResNet-18 forward pass.
    batch_size : int
        Images per forward pass.

    Returns
    -------
    dict
        Provenance written to the sidecar.
    """
    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    rng = np.random.default_rng(pool_seed)
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    model.eval().to(device)

    arrays = {}
    for split, pool_size in (("train", train_pool_size), ("test", test_pool_size)):
        images_name, labels_name = PCAM_FILES[split]
        all_labels = _read_labels(pcam_dir / labels_name)
        indices = _balanced_indices(all_labels, pool_size, rng)
        arrays[f"{split}_features"] = _embed(
            pcam_dir / images_name, indices, model, device, batch_size
        )
        arrays[f"{split}_labels"] = all_labels[indices]
        arrays[f"{split}_source_index"] = indices
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, extractor=np.array(EXTRACTOR_NAME), **arrays)
    provenance = {
        "extractor": EXTRACTOR_NAME,
        "train_pool": {"source": PCAM_FILES["train"][0], "size": int(train_pool_size)},
        "test_pool": {"source": PCAM_FILES["test"][0], "size": int(test_pool_size)},
        "pool_seed": pool_seed,
        "torch_device": device,
        "validity_label": "substitute-data",
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    return provenance
