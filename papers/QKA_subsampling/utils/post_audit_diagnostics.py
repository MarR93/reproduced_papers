"""Offline diagnostics behind the post-handoff audit corrections (2026-12-09).

Every check reads stored sweep artifacts under ``outdir/`` and does no training.
Each subcommand writes a CSV under ``results/post_audit/`` and prints the summary
numbers quoted in ``README.md`` ("Post-Audit Corrections") and ``LOG.md``
("Post-handoff audit corrections — 2026-12-09"). The PCam overlap, C1 interval,
speed-up, instability and fingerprint checks are recomputed inside
``notebook.ipynb`` Section 12 instead.

Subcommands:

``inventory``
    Run counts per sweep from ``summary.csv`` and the expected counts in each
    ``sweep_status.json``, and trajectory alignment (rows of ``thetas`` against
    rows of ``iterations.csv``, strictly increasing cost, pre- or post-update
    storage per optimiser).
``checkpoint``
    How the paper's stopping rule (lowest *recorded* loss) ranks against the
    deterministic full-kernel objective, for E1/E4 SPSA HE runs with s ∈ {1, 8}.
``b3-executed``
    The query-matched full-kernel control (B3) rebuilt with the sub-kernel's
    executed cost as the budget instead of its cost to the hindsight stop. It
    still uses the minimum recorded full-kernel loss within the budget, over
    every iteration (no 20-iteration checkpoints).
``fixed-budget``
    Exploratory, post hoc: for E1, E4 and E5, both arms are read at the latest
    parameter vector whose incurred cost fits a fixed budget, with no loss
    minimum. The budgets were chosen after the historical results had been
    seen.
``fidelity-kernel``
    Which formula reproduces ``merlin.algorithms.kernels.FidelityKernel`` on its
    docstring circuit.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/post_audit_diagnostics.py inventory
    .venv/bin/python papers/QKA_subsampling/utils/post_audit_diagnostics.py checkpoint
    .venv/bin/python papers/QKA_subsampling/utils/post_audit_diagnostics.py b3-executed
    .venv/bin/python papers/QKA_subsampling/utils/post_audit_diagnostics.py fixed-budget
    .venv/bin/python papers/QKA_subsampling/utils/post_audit_diagnostics.py fidelity-kernel
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parents[1]
for path in (REPO_ROOT, PAPER_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lib.circuits import FidelityKernel, build_ansatz, build_feature_map  # noqa: E402
from lib.data import load_dataset  # noqa: E402
from lib.evaluation import kernel_svc_metrics  # noqa: E402
from lib.kernel_training import svc_dual_loss  # noqa: E402

OUTDIR = PAPER_DIR / "outdir"
RESULTS_DIR = PAPER_DIR / "results" / "post_audit"
DATA_ROOT = Path(os.environ.get("DATA_DIR", REPO_ROOT / "data")).resolve()
GATE_GRIDS = (
    "e1_zz_spsa",
    "e2_zz_adam",
    "e3_zz_gd",
    "e4_coset_spsa",
    "e5_coset_adam",
    "e6_coset_gd",
)
T_975_FOUR_DOF = stats.t.ppf(0.975, 4)

# scikit-learn 1.9 deprecates SVC(probability=True), which the paper's ROC AUC
# convention needs; requirements.txt pins scikit-learn < 1.11.
warnings.filterwarnings("ignore", message="The `probability` parameter was deprecated")


def sweep_dir(prefix: str) -> Path:
    matches = sorted(OUTDIR.glob(f"sweep_{prefix}_2*"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected one sweep directory for {prefix}, found {matches}"
        )
    return matches[0]


def completed_runs(sweep: Path) -> pd.DataFrame:
    runs = pd.read_csv(sweep / "summary.csv")
    if not (runs.status == "COMPLETED").all():
        raise ValueError(f"{sweep.name} has runs that are not COMPLETED")
    runs["is_full"] = runs.subkernel_size == runs.num_train
    return runs


def run_config(run_dir: Path) -> dict:
    cfg = json.loads((run_dir / "config_snapshot.json").read_text())
    cfg["data_root"] = str(DATA_ROOT)
    # Phase 3 snapshots predate the kernel.backend key; those runs are gate-based.
    cfg["kernel"].setdefault("backend", "statevector")
    return cfg


class KernelContext:
    """Prepared train/test states for one (dataset, seed, ansatz), cached."""

    def __init__(self) -> None:
        self._cache: dict = {}

    def get(self, cfg: dict):
        seed = int(cfg["seed"])
        kernel_cfg = cfg["kernel"]
        key = (cfg["dataset"]["name"], seed, kernel_cfg["ansatz"])
        if key not in self._cache:
            splits = load_dataset(cfg, seed)
            kernel = FidelityKernel(
                build_feature_map(
                    kernel_cfg["feature_map"],
                    kernel_cfg["num_qubits"],
                    kernel_cfg["feature_map_options"],
                ),
                build_ansatz(
                    kernel_cfg["ansatz"],
                    kernel_cfg["num_qubits"],
                    kernel_cfg["ansatz_reps"],
                ),
            )
            self._cache[key] = (
                kernel,
                kernel.prepare(splits.train_features),
                kernel.prepare(splits.test_features),
                splits,
            )
        return self._cache[key]

    def test_roc_auc(self, cfg: dict, theta: np.ndarray) -> float:
        kernel, train_states, test_states, splits = self.get(cfg)
        return kernel_svc_metrics(
            kernel.matrix(train_states, theta),
            splits.train_labels,
            kernel.matrix(test_states, theta, train_states),
            splits.test_labels,
            1.0,
            int(cfg["seed"]),
        )["roc_auc"]


def write_csv(frame: pd.DataFrame, name: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    frame.to_csv(path, index=False)
    print(f"wrote {path.relative_to(REPO_ROOT)}")
    return path


def seed_t_interval(values: np.ndarray) -> tuple[float, float, float]:
    mean = float(np.mean(values))
    half = float(
        stats.t.ppf(0.975, len(values) - 1)
        * np.std(values, ddof=1)
        / np.sqrt(len(values))
    )
    return mean, mean - half, mean + half


# ---------------------------------------------------------------- inventory
def inventory() -> None:
    sweep_rows, alignment_rows = [], []
    for sweep in sorted(OUTDIR.glob("sweep_*")):
        status = json.loads((sweep / "sweep_status.json").read_text())
        runs = pd.read_csv(sweep / "summary.csv")
        sweep_rows.append(
            {
                "sweep": sweep.name,
                "included": "smoke" not in sweep.name,
                "expected_runs": status.get("expected_runs"),
                "summary_rows": len(runs),
                "completed": int((runs.status == "COMPLETED").sum()),
                "paper_code_sha256": status.get("code", {}).get("paper_code_sha256"),
                "paper_code_files": status.get("code", {}).get("paper_code_files"),
            }
        )
        if "smoke" in sweep.name or "_classical_" in sweep.name:
            continue
        for row in runs.itertuples():
            run_dir = sweep / row.run_dir
            trajectory = np.load(run_dir / "trajectory.npz")
            iterations = pd.read_csv(run_dir / "iterations.csv")
            cost = iterations.cumulative_queries_offdiag.to_numpy()
            alignment_rows.append(
                {
                    "optimizer": row.optimizer,
                    "rows_match": len(trajectory["thetas"]) == len(iterations),
                    "cost_increasing": bool((np.diff(cost) > 0).all()),
                    "first_row_is_theta_init": bool(
                        np.allclose(trajectory["thetas"][0], trajectory["theta_init"])
                    ),
                    "last_row_is_theta_final": bool(
                        np.allclose(trajectory["thetas"][-1], trajectory["theta_final"])
                    ),
                }
            )
    sweeps = pd.DataFrame(sweep_rows)
    write_csv(sweeps, "run_inventory.csv")
    included = sweeps[sweeps.included]
    print(
        f"included sweep directories: {len(included)}, runs: {included.summary_rows.sum()} "
        f"(completed {included.completed.sum()}); excluded smoke sweeps: "
        f"{(~sweeps.included).sum()} with {sweeps[~sweeps.included].summary_rows.sum()} runs"
    )
    alignment = pd.DataFrame(alignment_rows)
    print(f"runs with trajectories: {len(alignment)}")
    print(alignment.value_counts().to_string())


# ---------------------------------------------------------------- checkpoint
def checkpoint() -> None:
    contexts = KernelContext()
    rows = []
    for grid in ("e1_zz_spsa", "e4_coset_spsa"):
        sweep = sweep_dir(grid)
        runs = completed_runs(sweep)
        runs = runs[
            (runs.ansatz == "HE") & (runs.is_full | runs.num_subkernels.isin([1, 8]))
        ]
        for row in runs.itertuples():
            run_dir = sweep / row.run_dir
            cfg = run_config(run_dir)
            kernel, train_states, _, splits = contexts.get(cfg)
            trajectory = np.load(run_dir / "trajectory.npz")
            stop_index = int(trajectory["stop_index"])
            recorded = pd.read_csv(run_dir / "iterations.csv").loss.to_numpy()
            full_loss = np.array(
                [
                    svc_dual_loss(
                        kernel.matrix(train_states, theta), splits.train_labels, 1.0
                    )
                    for theta in trajectory["thetas"]
                ]
            )
            rows.append(
                {
                    "grid": grid,
                    "k": "full" if row.is_full else int(row.subkernel_size),
                    "s": int(row.num_subkernels),
                    "seed": int(row.seed),
                    "stop_iteration": stop_index + 1,
                    "full_loss_at_stop": full_loss[stop_index],
                    "full_loss_best": full_loss.min(),
                    "full_loss_final": full_loss[-1],
                    # Fraction of iterates whose full-kernel loss is lower than the
                    # selected one: 0 = the selected iterate is the true best.
                    "stop_percentile": float(
                        (full_loss < full_loss[stop_index]).mean()
                    ),
                    "spearman_recorded_vs_full": stats.spearmanr(
                        recorded, full_loss
                    ).statistic,
                }
            )
    frame = pd.DataFrame(rows)
    write_csv(frame, "checkpoint_selection.csv")
    summary = frame.groupby(["grid", "k", "s"]).agg(
        stop_percentile_median=("stop_percentile", "median"),
        spearman_median=("spearman_recorded_vs_full", "median"),
        full_loss_at_stop=("full_loss_at_stop", "mean"),
        full_loss_best=("full_loss_best", "mean"),
    )
    print(summary.round(3).to_string())


# ---------------------------------------------------------------- b3-executed
def matched_full_kernel_score(
    full_run_dir: Path,
    untrained_roc_auc: float,
    budget: float,
    contexts: KernelContext,
    scores: dict,
) -> tuple[float, bool]:
    """Full kernel at its lowest recorded loss within ``budget`` queries."""
    iterations = pd.read_csv(full_run_dir / "iterations.csv")
    affordable = iterations[iterations.cumulative_queries_offdiag <= budget]
    if affordable.empty:
        return float(untrained_roc_auc), True
    index = int(affordable.loss.to_numpy().argmin())
    if (full_run_dir, index) not in scores:
        theta = np.load(full_run_dir / "trajectory.npz")["thetas"][index]
        scores[(full_run_dir, index)] = contexts.test_roc_auc(
            run_config(full_run_dir), theta
        )
    return scores[(full_run_dir, index)], False


def b3_executed() -> None:
    contexts = KernelContext()
    scores: dict = {}
    rows = []
    for grid in GATE_GRIDS:
        sweep = sweep_dir(grid)
        runs = completed_runs(sweep)
        full_runs = {
            (row.ansatz, row.seed): row for row in runs[runs.is_full].itertuples()
        }
        for row in runs[~runs.is_full].itertuples():
            full_row = full_runs[(row.ansatz, row.seed)]
            matched, no_update = matched_full_kernel_score(
                sweep / full_row.run_dir,
                full_row.untrained_roc_auc,
                row.queries_offdiag_total,
                contexts,
                scores,
            )
            rows.append(
                {
                    "grid": grid,
                    "ansatz": row.ansatz,
                    "k": int(row.subkernel_size),
                    "s": int(row.num_subkernels),
                    "seed": int(row.seed),
                    "sub_roc_auc": row.roc_auc,
                    "matched_full_roc_auc": matched,
                    "matched_full_is_untrained": no_update,
                }
            )
    frame = pd.DataFrame(rows)
    frame["difference"] = frame.sub_roc_auc - frame.matched_full_roc_auc
    write_csv(frame, "b3_executed_budget.csv")
    cells = frame.groupby(["grid", "ansatz", "k", "s"])
    cell = cells.agg(
        mean=("difference", "mean"),
        sd=("difference", "std"),
        all_untrained=("matched_full_is_untrained", "all"),
    )
    cell["ceiling"] = cells.apply(
        lambda t: bool(
            (t.sub_roc_auc == 1).all() and (t.matched_full_roc_auc == 1).all()
        )
    )
    half = T_975_FOUR_DOF * cell.sd / np.sqrt(5)
    low, high = cell["mean"] - half, cell["mean"] + half
    informative = ~cell.all_untrained & ~cell.ceiling
    print(
        f"cells {len(cell)}; matched full kernel untrained in every seed "
        f"{int(cell.all_untrained.sum())}; both arms 1.0 on every seed "
        f"{int(cell.ceiling.sum())}; informative {int(informative.sum())}: "
        f"t-CI > 0 {int((low[informative] > 0).sum())}, "
        f"< 0 {int((high[informative] < 0).sum())}, "
        f"spans 0 {int(((low <= 0) & (high >= 0))[informative].sum())}"
    )


# ---------------------------------------------------------------- fixed-budget
FIXED_BUDGETS = (100_000, 1_000_000, 5_000_000)


def available_vectors(run_dir: Path, optimizer: str) -> list[tuple[int, np.ndarray]]:
    """(cost incurred, parameter vector available after paying it), in order."""
    costs = pd.read_csv(run_dir / "iterations.csv").cumulative_queries_offdiag
    trajectory = np.load(run_dir / "trajectory.npz")
    thetas = trajectory["thetas"]
    vectors = [(0, trajectory["theta_init"])]
    for index, cost in enumerate(costs.to_numpy()):
        if optimizer == "ADAM":
            # ADAM logs the point *before* each update, so iteration t produces
            # thetas[t + 1] (theta_final after the last iteration).
            produced = (
                thetas[index + 1]
                if index + 1 < len(thetas)
                else trajectory["theta_final"]
            )
        else:
            # SPSA and GD log the point after each update.
            produced = thetas[index]
        vectors.append((int(cost), produced))
    return vectors


def fixed_budget() -> None:
    contexts = KernelContext()
    scores: dict = {}
    rows = []
    for grid in ("e1_zz_spsa", "e4_coset_spsa", "e5_coset_adam"):
        sweep = sweep_dir(grid)
        for row in completed_runs(sweep).itertuples():
            run_dir = sweep / row.run_dir
            cfg = run_config(run_dir)
            vectors = available_vectors(run_dir, row.optimizer)
            for budget in FIXED_BUDGETS:
                index = max(i for i, (cost, _) in enumerate(vectors) if cost <= budget)
                if (run_dir, index) not in scores:
                    scores[(run_dir, index)] = contexts.test_roc_auc(
                        cfg, vectors[index][1]
                    )
                rows.append(
                    {
                        "grid": grid,
                        "ansatz": row.ansatz,
                        "k": "full" if row.is_full else int(row.subkernel_size),
                        "s": int(row.num_subkernels),
                        "seed": int(row.seed),
                        "budget": budget,
                        "roc_auc": scores[(run_dir, index)],
                        "no_update": index == 0,
                        "ended_under_budget": index == len(vectors) - 1
                        and vectors[-1][0] < budget,
                    }
                )
    frame = pd.DataFrame(rows)
    write_csv(frame, "fixed_budget_latest_iterate.csv")
    full = frame[frame.k == "full"].set_index(["grid", "ansatz", "seed", "budget"])
    sub = frame[frame.k != "full"].copy()
    keys = list(zip(sub.grid, sub.ansatz, sub.seed, sub.budget))
    sub["full_roc_auc"] = full.loc[keys, "roc_auc"].to_numpy()
    sub["full_no_update"] = full.loc[keys, "no_update"].to_numpy()
    sub["difference"] = sub.roc_auc - sub.full_roc_auc
    print(f"SVC evaluations: {len(scores)}")
    for (grid, budget), table in sub.groupby(["grid", "budget"]):
        cells = table.groupby(["ansatz", "k", "s"])
        cell_mean = cells.difference.mean()
        half = T_975_FOUR_DOF * cells.difference.std() / np.sqrt(5)
        low, high = cell_mean - half, cell_mean + half
        ceiling = cells.apply(
            lambda t: bool((t.roc_auc == 1).all() and (t.full_roc_auc == 1).all())
        )
        mean, lo, hi = seed_t_interval(
            table.groupby("seed").difference.mean().to_numpy()
        )
        print(
            f"{grid} B={budget:>9,}: sub - full {mean:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
            f"cell CI > 0 {int((low > 0).sum())}, < 0 {int((high < 0).sum())}, "
            f"spans 0 {int(((low <= 0) & (high >= 0)).sum())} | ceiling {int(ceiling.sum())} | "
            f"full arm no update {int(cells.full_no_update.all().sum())} | "
            f"sub run ended under budget {int(cells.ended_under_budget.all().sum())}"
        )


# ---------------------------------------------------------------- fidelity-kernel
def fidelity_kernel() -> None:
    import perceval as pcvl
    import torch
    from merlin.algorithms.kernels import FeatureMap
    from merlin.algorithms.kernels import FidelityKernel as MerlinFidelityKernel
    from perceval.components import BS, PS

    def circuit(point=None):
        phase_0 = pcvl.P("X0") if point is None else float(point[0])
        phase_1 = pcvl.P("X1") if point is None else float(point[1])
        return pcvl.Circuit(2) // PS(phase_0) // BS() // PS(phase_1) // BS()

    points = np.array([[0.1, 0.4], [1.3, -0.7], [2.2, 0.9]])
    merlin_kernel = (
        MerlinFidelityKernel(
            FeatureMap(circuit(), input_size=2, input_parameters="X"),
            input_state=[1, 1],
            force_psd=False,
        )(torch.tensor(points))
        .detach()
        .numpy()
    )

    def unitary(point):
        return np.array(circuit(point).compute_unitary())

    def permanent_2x2(matrix):
        # Amplitude <1,1| M |1,1> for two photons in two modes.
        return matrix[0, 0] * matrix[1, 1] + matrix[0, 1] * matrix[1, 0]

    candidates = {
        "documented |<s|U(x')^dag U(x)|s>|^2": lambda a, b: (
            abs(permanent_2x2(unitary(b).conj().T @ unitary(a))) ** 2
        ),
        "implemented |<s|U(x) U(x')^dag|s>|^2": lambda a, b: (
            abs(permanent_2x2(unitary(a) @ unitary(b).conj().T)) ** 2
        ),
    }
    rows = []
    for name, formula in candidates.items():
        reference = np.array([[formula(a, b) for b in points] for a in points])
        rows.append(
            {
                "formula": name,
                "max_abs_difference_to_FidelityKernel": float(
                    np.abs(reference - merlin_kernel).max()
                ),
            }
        )
    frame = pd.DataFrame(rows)
    write_csv(frame, "merlin_fidelity_kernel_definition.csv")
    print(frame.to_string(index=False))


COMMANDS = {
    "inventory": inventory,
    "checkpoint": checkpoint,
    "b3-executed": b3_executed,
    "fixed-budget": fixed_budget,
    "fidelity-kernel": fidelity_kernel,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=sorted(COMMANDS))
    COMMANDS[parser.parse_args().command]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
