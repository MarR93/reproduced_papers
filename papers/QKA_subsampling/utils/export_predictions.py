"""Recompute per-test-point SVC outputs of finished QKA runs (offline analysis).

Runs store aggregate metrics only. The predeclared paired bootstrap (seeds x
test points, LOG.md "Sweep plan") needs the test scores, so this script
rebuilds the kernel of each run from its ``config_snapshot.json`` and
``trajectory.npz`` and refits the SVC exactly as ``lib.evaluation`` does. Every
recomputed metric is checked against the run's ``metrics.json`` before the
scores are written, so a mismatch fails loudly instead of producing a
different evaluation.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/export_predictions.py \
        papers/QKA_subsampling/outdir/sweep_<id> [--workers 4]

Writes ``outdir/analysis/<sweep_id>/predictions/<run_label>.npz`` with, per
evaluated kernel (``trained_at_stop``, ``untrained``, ``feature_map_only``):
``<name>_proba``, ``<name>_decision``, ``<name>_predicted``; plus
``test_labels``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parents[1]
sys.path.insert(0, str(PAPER_DIR))

from lib.data import load_dataset  # noqa: E402
from lib.evaluation import select_svc_c  # noqa: E402
from lib.runner import _build_kernels, _complex_dtype  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

logger = logging.getLogger("export_predictions")

EVALUATED_KERNELS = ("trained_at_stop", "untrained", "feature_map_only")
METRIC_KEYS = ("roc_auc", "roc_auc_decision", "f1_weighted", "accuracy")
TOLERANCE = 1e-9


def _svc_outputs(train_kernel, train_labels, test_kernel, svc_c, seed):
    """Same SVC as ``lib.evaluation.kernel_svc_metrics``, returning the scores."""
    svc = SVC(kernel="precomputed", C=svc_c, probability=True, random_state=seed)
    svc.fit(train_kernel, train_labels)
    positive_column = list(svc.classes_).index(svc.classes_.max())
    return {
        "proba": svc.predict_proba(test_kernel)[:, positive_column],
        "decision": svc.decision_function(test_kernel),
        "predicted": svc.predict(test_kernel),
    }


def export_run(run_dir: Path, output_path: Path, data_root: Path) -> str:
    """Recompute, verify and save the test scores of one run.

    Raises
    ------
    ValueError
        If a recomputed metric differs from ``metrics.json``.
    """
    cfg = json.loads((run_dir / "config_snapshot.json").read_text())
    cfg["data_root"] = str(data_root)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    seed = int(cfg["seed"])
    kernel_cfg, evaluation_cfg = cfg["kernel"], cfg["evaluation"]
    splits = load_dataset(cfg, seed)
    # Phase 3 snapshots predate ``kernel.backend``; every one of them used the
    # gate (statevector) kernel, so the key is filled in only for those.
    kernel_cfg.setdefault("backend", "statevector")
    trained, plain, _ = _build_kernels(kernel_cfg, _complex_dtype(cfg))
    trajectory = np.load(run_dir / "trajectory.npz")
    thetas = {
        "trained_at_stop": trajectory["thetas"][int(trajectory["stop_index"])],
        "untrained": trajectory["theta_init"],
        "feature_map_only": np.zeros(0),
    }
    saved = {"test_labels": splits.test_labels}
    for name in EVALUATED_KERNELS:
        if name not in metrics["evaluation"]:
            continue
        kernel = plain if name == "feature_map_only" else trained
        prepared_train = kernel.prepare(splits.train_features)
        prepared_test = kernel.prepare(splits.test_features)
        train_matrix = kernel.matrix(prepared_train, thetas[name])
        test_matrix = kernel.matrix(prepared_test, thetas[name], prepared_train)
        if evaluation_cfg["svc_c"] == "select":
            svc_c, _ = select_svc_c(
                train_matrix,
                splits.train_labels,
                [float(value) for value in evaluation_cfg["c_grid"]],
                float(evaluation_cfg["validation_fraction"]),
                seed,
            )
        else:
            svc_c = float(evaluation_cfg["svc_c"])
        outputs = _svc_outputs(
            train_matrix, splits.train_labels, test_matrix, svc_c, seed
        )
        recomputed = {
            "roc_auc": roc_auc_score(splits.test_labels, outputs["proba"]),
            "roc_auc_decision": roc_auc_score(splits.test_labels, outputs["decision"]),
            "f1_weighted": f1_score(
                splits.test_labels, outputs["predicted"], average="weighted"
            ),
            "accuracy": accuracy_score(splits.test_labels, outputs["predicted"]),
        }
        for key in METRIC_KEYS:
            stored = metrics["evaluation"][name][key]
            if abs(recomputed[key] - stored) > TOLERANCE:
                raise ValueError(
                    f"{run_dir}: {name}.{key} recomputed {recomputed[key]!r} != stored {stored!r}"
                )
        for key, value in outputs.items():
            saved[f"{name}_{key}"] = value
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **saved)
    return str(output_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("DATA_DIR", REPO_ROOT / "data")),
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    sweep_dir = args.sweep_dir.resolve()
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    output_dir = PAPER_DIR / "outdir" / "analysis" / status["sweep_id"] / "predictions"
    jobs = [
        (
            sweep_dir / entry["run_dir"],
            output_dir / f"{entry['run_label']}.npz",
            args.data_root.resolve(),
        )
        for entry in status["runs"]
        if entry["status"] == "COMPLETED"
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for path in pool.map(export_run, *zip(*jobs)):
            logger.info("PREDICTIONS_WRITTEN | path=%s", path)
    logger.info(
        "EXPORT_COMPLETED | sweep_id=%s | runs=%d | verified_against=metrics.json (tol %g)",
        status["sweep_id"],
        len(jobs),
        TOLERANCE,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
