"""Precompute the validation or test ground states of one config into the cache.

Every n = 16 QCNN run is scored on the same fixed-seed validation and test
points, so diagonalizing them once and memory-mapping the result saves about
0.3 s per state per run. The couplings are sampled exactly as
``lib.data.split_couplings`` does, and the loader re-checks them on use.

Writes, under ``<data_root>/QML_generalization_few_data/ground_states/``:

- ``n<n>_<split>_seed<seed>_states.npy``: float64 ``(count, 2**n)``;
- ``n<n>_<split>_seed<seed>_meta.npz``: ``j1``, ``j2``, ``label``, ``gap``,
  ``energy``, ``compute_gap``;
- ``n<n>_<split>_seed<seed>_build.log`` and ``..._build.json`` (provenance).

Usage, from the paper folder::

    python utils/build_ground_state_cache.py --config configs/qcnn_fig2b_reduced.json \\
        --split test --workers 4
"""

from __future__ import annotations

import argparse
import copy
import logging
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
sys.path[:0] = [str(REPO_ROOT), str(PROJECT_DIR)]

from lib.data import CACHED_SPLITS, ground_state_cache_paths, split_couplings  # noqa: E402
from lib.experiment_logging import configure_logging, git_state, utc_now, write_json  # noqa: E402
from lib.hamiltonian import ground_state, phase_labels  # noqa: E402
from numpy.lib.format import open_memmap  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from runtime_lib.config import deep_update, load_config  # noqa: E402
from runtime_lib.data_paths import resolve_data_root  # noqa: E402

logger = logging.getLogger("build_ground_state_cache")
CHUNK = 50


def resolve_config(
    config_path: str, data_root: str | None, n_qubits: int | None
) -> dict:
    """Defaults overlaid with one named config, as the shared runtime does."""
    cfg = load_config(PROJECT_DIR / "configs" / "defaults.json")
    cfg = deep_update(copy.deepcopy(cfg), load_config(PROJECT_DIR / config_path))
    if n_qubits is not None:
        cfg["data"]["n_qubits"] = n_qubits
    cfg["data_root"] = str(
        resolve_data_root(data_root or cfg["data_root"], PROJECT_DIR)
    )
    return cfg


def _solve(task: tuple[int, float, float, bool]) -> tuple[np.ndarray, float, float]:
    n_qubits, j1, j2, compute_gap = task
    with threadpool_limits(limits=1):
        return ground_state(n_qubits, j1, j2, compute_gap=compute_gap)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--config", required=True, help="Config relative to the paper folder"
    )
    parser.add_argument("--split", required=True, choices=CACHED_SPLITS)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument(
        "--n-qubits", type=int, default=None, help="Override data.n_qubits"
    )
    parser.add_argument("--data-root", default=None)
    args = parser.parse_args(argv)

    cfg = resolve_config(args.config, args.data_root, args.n_qubits)
    data_cfg = cfg["data"]
    n_qubits = int(data_cfg["n_qubits"])
    compute_gap = bool(data_cfg["compute_gap"])
    seed = (
        data_cfg["validation_seed"]
        if args.split == "validation"
        else data_cfg["test_seed"]
    )
    states_path, meta_path = ground_state_cache_paths(
        cfg["data_root"], n_qubits, args.split, seed
    )
    states_path.parent.mkdir(parents=True, exist_ok=True)
    stem = states_path.name.removesuffix("_states.npy")
    configure_logging(states_path.parent / f"{stem}_build.log")
    if states_path.exists() or meta_path.exists():
        raise FileExistsError(
            f"Cache already exists: {states_path}; remove it to rebuild"
        )

    j1, j2, _ = split_couplings(cfg, args.split)
    count = len(j1)
    provenance = {
        "started_at": utc_now(),
        "completed_at": None,
        "status": "RUNNING",
        "code": git_state(REPO_ROOT),
        "config": args.config,
        "n_qubits": n_qubits,
        "split": args.split,
        "seed": int(seed),
        "count": count,
        "compute_gap": compute_gap,
        "workers": args.workers,
    }
    write_json(states_path.parent / f"{stem}_build.json", provenance)
    logger.info(
        "CACHE_BUILD_STARTED | path=%s | n_qubits=%d | split=%s | seed=%d | count=%d | workers=%d",
        states_path,
        n_qubits,
        args.split,
        seed,
        count,
        args.workers,
    )
    partial_states = states_path.with_suffix(".partial.npy")
    states = open_memmap(
        partial_states, mode="w+", dtype=np.float64, shape=(count, 2**n_qubits)
    )
    gaps = np.full(count, np.nan)
    energies = np.full(count, np.nan)
    tasks = [(n_qubits, float(a), float(b), compute_gap) for a, b in zip(j1, j2)]
    started = time.time()
    with Pool(processes=args.workers) as pool:
        for index, (state, energy, gap) in enumerate(
            pool.imap(_solve, tasks, chunksize=4)
        ):
            states[index] = state
            energies[index] = energy
            gaps[index] = gap
            if (index + 1) % CHUNK == 0 or index + 1 == count:
                elapsed = time.time() - started
                logger.info(
                    "CACHE_BUILD_PROGRESS | done=%d/%d | elapsed_s=%.0f | eta_s=%.0f",
                    index + 1,
                    count,
                    elapsed,
                    elapsed / (index + 1) * (count - index - 1),
                )
    states.flush()
    del states
    np.savez(
        meta_path,
        j1=j1,
        j2=j2,
        label=phase_labels(j1, j2),
        gap=gaps,
        energy=energies,
        compute_gap=np.array(compute_gap),
    )
    partial_states.rename(states_path)
    provenance.update(
        status="COMPLETED", completed_at=utc_now(), seconds=time.time() - started
    )
    write_json(states_path.parent / f"{stem}_build.json", provenance)
    logger.info(
        "CACHE_BUILD_COMPLETED | path=%s | seconds=%.0f",
        states_path,
        time.time() - started,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
