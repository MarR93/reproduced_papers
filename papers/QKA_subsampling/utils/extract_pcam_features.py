"""Build the cached PCam ResNet-18 embeddings used by the ``pcam`` dataset.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/extract_pcam_features.py

Writes ``data/QKA_subsampling/pcam_substitute/features/resnet18_imagenet1k_v1.npz``
and a ``.json`` provenance sidecar. Downloads the torchvision ResNet-18 weights
(~45 MB) into the torch hub cache on first use.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER_DIR))
sys.path.insert(0, str(PAPER_DIR.parents[1]))

from lib.pcam_features import extract_pcam_features  # noqa: E402

from runtime_lib.data_paths import resolve_data_root  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Shared data root (default: DATA_DIR or <repo>/data)",
    )
    parser.add_argument("--train-pool-size", type=int, default=8192)
    parser.add_argument("--test-pool-size", type=int, default=4096)
    parser.add_argument("--pool-seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    data_root = resolve_data_root(args.data_root)
    pcam_dir = data_root / "QKA_subsampling" / "pcam_substitute"
    output = pcam_dir / "features" / "resnet18_imagenet1k_v1.npz"
    provenance = extract_pcam_features(
        pcam_dir,
        output,
        train_pool_size=args.train_pool_size,
        test_pool_size=args.test_pool_size,
        pool_seed=args.pool_seed,
        device=args.device,
        batch_size=args.batch_size,
    )
    logging.info("PCAM_FEATURES_WRITTEN | path=%s | provenance=%s", output, provenance)


if __name__ == "__main__":
    main()
