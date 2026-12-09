"""Build ``notebook.ipynb`` (Phase 7 scientific walkthrough) from cell sources.

The notebook is the reproduction's primary entry point. This script is its
source of truth: edit the cells here, rebuild, then execute with
``utils/execute_notebook.py``.

Usage (from the repository root)::

    .venv/bin/python papers/QKA_subsampling/utils/build_notebook.py
    .venv/bin/python papers/QKA_subsampling/utils/execute_notebook.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat

PAPER_DIR = Path(__file__).resolve().parents[1]
CELLS: list = []


def md(source: str) -> None:
    CELLS.append(nbformat.v4.new_markdown_cell(source.strip("\n")))


def code(source: str) -> None:
    CELLS.append(nbformat.v4.new_code_cell(source.strip("\n")))


# ---------------------------------------------------------------- title, setup
md(r"""
# Sub-sampled Quantum Kernel Alignment: a reproduction

**Paper:** M. E. Sahin, B. C. B. Symons, P. Pati, F. Minhas, D. Millar,
M. Gabrani, S. Mensa, J. L. Robertus, *Efficient Parameter Optimisation for
Quantum Kernel Alignment: A Sub-sampling Approach in Variational Training*,
Quantum 8, 1502 (2024), [arXiv:2401.02879](https://arxiv.org/abs/2401.02879).

This notebook presents the reproduction as a scientific argument. It states
the paper's claim, shows how the method works, reruns a small part of the
experiments live, and then loads the full stored results to test the claim
against baselines and controls.

**Labels.** Every result carries one of these labels:

| Label | Meaning |
|---|---|
| `paper-accurate` | The paper's data (or its generator), its App. A hyperparameters, 5 seeds |
| `substitute-data` | PCam features instead of the unavailable BRACS features |
| `partial` | Reduced compute (3 seeds; maxiter 100 for NBU vs AFD ADAM/GD) |
| `control` | An added run or evaluation that tests an alternative explanation |
| `MerLin adaptation` | Photonic kernel, simulated; not a reproduction of the paper |

**Live vs stored.** Sections 4–6 and part of 11 run live, in about one minute
on a laptop CPU (Apple M4). Everything else loads stored results from `results/` and
`outdir/`. Each stored table names its source file.

**Post-audit note (2026-12-09).** Sections 7–10 present the results as they were
issued at handoff. Section 12 recomputes the corrections from a later review and
qualifies them. Accuracy at an equal executed budget is unresolved, most
"equivalent" cells sit at the ceiling, and the two PCam configs are one task.
The conclusion (Section 13) uses the qualified verdicts.
""")

code(r"""
%matplotlib inline
import json
import logging
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAPER_DIR = Path.cwd().resolve()
if not (PAPER_DIR / "lib" / "runner.py").exists():
    raise RuntimeError("Run this notebook from papers/QKA_subsampling")
REPO_ROOT = PAPER_DIR.parents[1]
for path in (REPO_ROOT, PAPER_DIR, PAPER_DIR / "utils"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lib.circuits import Ansatz, CovariantFeatureMap, FidelityKernel, ZZFeatureMap
from lib.data import load_dataset
from lib.kernel_training import QueryCounter, SubkernelObjective, queries_symmetric, svc_dual_loss
from lib.runner import _build_kernels, _complex_dtype, train_and_evaluate
from lib.sampling import build_sampler
from plot_style import SERIES_COLORS, SERIES_MARKERS, apply_style
from runtime_lib.config import deep_update, load_config

import warnings

# scikit-learn 1.9 deprecates SVC(probability=True), which the paper's ROC AUC
# convention needs; requirements.txt pins scikit-learn < 1.11.
warnings.filterwarnings("ignore", message="The `probability` parameter was deprecated", category=FutureWarning)
# Run logs go to each run's run.log; keep the notebook output readable.
logging.getLogger().setLevel(logging.WARNING)
for name in ("lib", "runtime_lib", "merlin", "perceval"):
    logging.getLogger(name).setLevel(logging.WARNING)

DATA_ROOT = Path(os.environ.get("DATA_DIR", REPO_ROOT / "data")).resolve()
RESULTS = PAPER_DIR / "results"
OUTDIR = PAPER_DIR / "outdir"
LIVE_DIR = OUTDIR / "notebook_live"
apply_style()
%matplotlib inline
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)


def experiment_config(name: str, **training) -> dict:
    # Same layering as the shared runtime: defaults.json, then the named config.
    cfg = deep_update(load_config(PAPER_DIR / "configs" / "defaults.json"),
                      load_config(PAPER_DIR / "configs" / f"{name}.json"))
    cfg["training"].update(training)
    cfg["data_root"] = str(DATA_ROOT)
    return cfg


def sweep_dir(prefix: str) -> Path:
    matches = sorted(OUTDIR.glob(f"sweep_{prefix}_2*"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one sweep directory for {prefix}, found {matches}")
    return matches[0]


print("data root:", DATA_ROOT)
""")

# ---------------------------------------------------------------- section 1
md(r"""
## 1. Problem statement and the paper's claim

**Quantum kernel alignment (QKA)** trains a parameterised layer $U(\theta)$
inside a quantum fidelity kernel, so that the kernel separates the classes
better. Each training step needs the whole $m \times m$ training kernel, which
is $O(m^2)$ quantum circuits. That cost limits QKA to small datasets.

**The paper's proposal:** at each optimiser iteration, estimate the loss on
$s$ random *sub-kernels* of $k \ll m$ training points instead. Use the full
kernel only once, at the end, to train the final SVC.

**Claims tested here:**

| ID | Claim | Kind |
|---|---|---|
| C1 | Sub-kernel QKA keeps test ROC AUC / F1 comparable to full-kernel QKA | primary |
| C2 | It needs far fewer circuit queries (×25 ZZ, ×10 Coset, ×1.6·10³ BRACS) | primary |
| C3 | $k$ and $s$ need not grow with $m$ | primary |
| C4, C5 | Sub-kernels need more iterations; the result holds across ansätze and optimisers | secondary |
| C6 | On BRACS, QKA is comparable to classical kernels and a GNN | secondary |

**Research question.** For $k \ll m$, does sub-kernel QKA reach a test ROC AUC
within ±0.02 of full-kernel QKA, while using fewer circuit queries to reach
its stopping point? Is it better than simply training the full kernel for
the same number of queries?

**What would weaken the claim:**

- equivalence within ±0.02 is not shown, or the sub-kernel is reliably worse
  (C1);
- the full kernel, stopped at the same query budget, does as well (C2);
- the untrained kernel already scores as well, so training does not matter;
- the query saving vanishes, or grows with $m$ (C3).

**Kinds of evidence in this notebook:**

- *faithful reproduction:* E1–E6 (ZZ and Coset grids);
- *substitute reproduction:* E7–E8 on PCam;
- *controls:* B2 untrained kernel, B3 query-matched full kernel, B4 feature
  map only, final iterate;
- *robustness:* seeds, bootstrap intervals, m-scaling, the authors' code
  variant;
- *extension:* the MerLin photonic kernel (Section 11).
""")

# ---------------------------------------------------------------- section 2
md(r"""
## 2. Data, splits, metrics and evaluation protocol

| Dataset | Source | Train / test | Features | Label |
|---|---|---|---|---|
| ZZ "ad hoc" | Generated by `qiskit_machine_learning.datasets.ad_hoc_data` (gap 0.2) | 96 / 32 | 2 | `paper-accurate` |
| Labeling Cosets with Error | `dataset_graph7.csv` from the authors' branch (SHA-256 verified) | 96 / 32 | 14 | `paper-accurate` |
| PCam (for BRACS) | ResNet-18 embeddings + PCA(10) fitted on each seed's training sample | 1,566 / 275 and 2,796 / 524 | 10 | `substitute-data` |

Each seed (0–4) fixes the data split or generation, the initial parameters
$\theta_\text{init}$ and the sub-kernel draws. Within a seed, every method
sees the same split and the same $\theta_\text{init}$, so comparisons are
paired.

**Protocol** (fixed before any run; `LOG.md`, "Fair Baseline Plan" and
"Sweep plan"):

- **Primary metric:** test ROC AUC from `predict_proba`, as in the authors'
  code. Weighted F1 is secondary. Higher is better.
- **Checkpoint:** the first iteration with the lowest recorded training loss.
  This is the paper's rule. It is chosen in hindsight, and for sub-kernels it
  compares losses on different random subsets (Section 12).
- **Equivalence:** the paired 95 % bootstrap CI (seeds × test points) of
  sub-kernel minus full kernel lies inside ±0.02 ROC AUC and ±0.05 F1.
- **Queries:** $s \cdot k(k-1)/2$ fidelity circuits per loss evaluation,
  counted up to the stopping point. This is a prefix of the executed cost,
  because every run executed all its iterations (Section 12). Speed-up = full-kernel queries /
  sub-kernel queries, paired by seed.
- **No test-set selection.** ZZ and Coset use SVC $C = 1$. PCam selects $C$
  on a 20 % validation split of the training set. The test set is evaluated
  once per run.
""")

code(r"""
splits = {}
for name in ("zz_spsa_original", "coset_spsa_original", "bracs_af_vs_d_spsa_pcam"):
    cfg = experiment_config(name)
    data = load_dataset(cfg, seed=0)
    splits[cfg["dataset"]["name"]] = data
    shared_rows = (data.train_features[:, None, :] == data.test_features[None, :, :]).all(-1).sum()
    print(f"{cfg['dataset']['name']:>14}: train {data.train_features.shape}, "
          f"test {data.test_features.shape}, train classes {np.bincount((data.train_labels > 0).astype(int))}, "
          f"test classes {np.bincount((data.test_labels > 0).astype(int))}, "
          f"rows shared by train and test: {shared_rows}")
""")

md(r"""
- **Class balance:** ZZ and PCam splits are exactly balanced. Coset is a
  seeded random 96 / 32 split of a 64 / 64 file, so its splits are only near
  balanced (45 / 51 for seed 0).
- **No overlap:** no test row also appears in the training set.
- **Integrity:** the Coset loader checks the file's SHA-256 before use and
  fails if it differs.
""")

# ---------------------------------------------------------------- section 3
md(r"""
## 3. The method in equations

**Kernel.** The trainable layer acts before the feature map (paper Eq. 1):

$$|\psi(x;\theta)\rangle = U_\phi(x)\,U(\theta)\,|0\rangle^{\otimes n},
\qquad K_\theta(x, x') = |\langle\psi(x;\theta)|\psi(x';\theta)\rangle|^2 .$$

**Loss.** The loss is the optimal SVM dual objective on the kernel (Qiskit
`SVCLoss`). Lower values mean a better-aligned kernel:

$$L(\theta) = \sum_i a_i - \tfrac12 \sum_{ij} a_i a_j y_i y_j K_\theta(x_i, x_j),$$

where $a$ are the optimal SVC multipliers for $K_\theta$.

**Sub-kernel estimator.** At each optimiser iteration, draw $s$
class-balanced subsets $S_1,\dots,S_s$ of $k$ training points and average the
loss over them:

$$\hat L(\theta) = \frac1s \sum_{j=1}^{s} L\!\left(K_\theta[S_j, S_j]\right).$$

With $k = m$ and $s = 1$, this is exactly the full-kernel loss.

**Cost.** A symmetric kernel with unit diagonal needs $k(k-1)/2$ circuits.
One loss evaluation therefore costs $s\,k(k-1)/2$ queries. SPSA makes 3 loss
evaluations per iteration; ADAM and GD make $p + 1$ for $p$ parameters (finite
differences).

The full kernel costs $O(m^2 T)$ over $T$ iterations; sub-kernels cost
$O(s\,k^2\,T')$. Sub-kernels save queries whenever $T' < m^2 T / (s k^2)$.
The paper gives no guarantee on $T'$, and argues empirically that $T'$ does
not grow with $m$ (claim C3).

**Stopping rule.** Train to `maxiter`, then keep $\theta$ at the first
iteration with the lowest *recorded* loss. Note the consequence: with
sub-kernels, each recorded loss is computed on different data. Section 5
shows how noisy that makes the rule.
""")

# ---------------------------------------------------------------- section 4
md(r"""
## 4. Known-answer sanity checks

Before trusting any result, check each component against an independent
reference. The paper used Qiskit; this reproduction uses a vectorised numpy
simulator, so the first checks compare it with Qiskit statevectors.
""")

code(r"""
from qiskit import QuantumCircuit
from qiskit.circuit.library import efficient_su2, real_amplitudes, zz_feature_map
from qiskit.quantum_info import Statevector
from qiskit_machine_learning.utils.loss_functions import SVCLoss
from lib.circuits import COSET_ENTANGLER_MAP


def bind(circuit, values):
    return circuit.assign_parameters(dict(zip(circuit.parameters, values)))


def qiskit_covariant(features, num_qubits):
    circuit = QuantumCircuit(num_qubits)
    for source, target in COSET_ENTANGLER_MAP:
        circuit.cz(source, target)
    for qubit in range(num_qubits):
        circuit.rz(-2 * features[2 * qubit + 1], qubit)
        circuit.rx(-2 * features[2 * qubit], qubit)
    return circuit


def max_state_error(ours, reference):
    # States are compared up to a global phase.
    phase = np.vdot(reference, ours)
    return np.abs(ours * np.conj(phase) / abs(phase) - reference).max()


rng = np.random.default_rng(0)
checks = []
for label, ansatz_name, num_qubits, feature_map, qiskit_map in (
    ("ZZ map after HE (2 qubits)", "HE", 2, ZZFeatureMap(2, reps=2),
     lambda x: bind(zz_feature_map(2, reps=2), x)),
    ("Covariant map after RA (7 qubits)", "RA", 7, CovariantFeatureMap(7),
     lambda x: qiskit_covariant(x, 7)),
):
    ansatz = Ansatz(ansatz_name, num_qubits, reps=3)
    reference_ansatz = (efficient_su2 if ansatz_name == "HE" else real_amplitudes)(num_qubits, reps=3)
    theta = rng.uniform(-np.pi, np.pi, ansatz.num_parameters)
    features = rng.uniform(-1, 1, (4, 2 if num_qubits == 2 else 14))
    ours = feature_map.apply(feature_map.prepare(features), ansatz.state(theta))
    errors = []
    for state, x in zip(ours, features):
        circuit = bind(reference_ansatz, theta)
        circuit.compose(qiskit_map(x), inplace=True)
        errors.append(max_state_error(state, Statevector(circuit).data))
    checks.append({"check": label, "parameters": ansatz.num_parameters,
                   "max |state error|": max(errors)})

# Loss: our SVC dual objective against Qiskit's SVCLoss on the same kernel matrix.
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


reference_loss = SVCLoss(C=1.0).evaluate(theta, PrecomputedKernel(), features, labels)
checks.append({"check": "SVC dual loss vs Qiskit SVCLoss", "parameters": kernel.num_parameters,
               "max |state error|": abs(svc_dual_loss(matrix, labels, 1.0) - reference_loss)})
pd.DataFrame(checks)
""")

code(r"""
# Kernel properties, query counting and the k = m identity.
coset_cfg = experiment_config("coset_spsa_original")
coset_cfg["kernel"]["ansatz"] = "HE"
coset = splits["coset"]
gate_kernel, _, _ = _build_kernels(coset_cfg["kernel"], _complex_dtype(coset_cfg))
prepared = gate_kernel.prepare(coset.train_features)
theta0 = np.random.default_rng(1).uniform(-np.pi, np.pi, gate_kernel.num_parameters) * 0.25
full_matrix = gate_kernel.matrix(prepared, theta0)
eigenvalues = np.linalg.eigvalsh(full_matrix)

counter = QueryCounter()
counter.add([8, 8, 8, 8])
full_objective = SubkernelObjective(
    gate_kernel, prepared, coset.train_labels,
    build_sampler("stratified_epoch", coset.train_labels, coset.train_labels.size, np.random.default_rng(0)),
    num_subkernels=1, switching="per_iteration", svc_c=1.0)
sampler = build_sampler("stratified_epoch", coset.train_labels, 8, np.random.default_rng(0))
# Each class contributes 4 points per draw; the smaller class (45 points) is
# exhausted after 11 draws, so 11 draws must hold 88 distinct points.
draws = [sampler.draw(1)[0] for _ in range(11)]
first_epoch = np.concatenate(draws)

pd.DataFrame([
    {"check": "kernel symmetric", "value": np.abs(full_matrix - full_matrix.T).max(), "expected": 0},
    {"check": "kernel diagonal", "value": np.abs(np.diag(full_matrix) - 1).max(), "expected": 0},
    {"check": "smallest eigenvalue (PSD)", "value": eigenvalues.min(), "expected": ">= -1e-10"},
    {"check": "queries for s=4, k=8", "value": counter.queries_offdiag, "expected": 4 * queries_symmetric(8)},
    {"check": "k = m objective minus full loss", "value": full_objective(theta0) - svc_dual_loss(full_matrix, coset.train_labels, 1.0), "expected": 0},
    {"check": "k = 8 subsets with 4 + 4 classes", "value": sum(np.bincount((coset.train_labels[d] > 0).astype(int)).tolist() == [4, 4] for d in draws), "expected": 11},
    {"check": "distinct points in 11 draws (no reuse within an epoch)", "value": np.unique(first_epoch).size, "expected": 88},
])
""")

md(r"""
**Observation.**

- The simulator matches Qiskit statevectors to about 1e-15.
- The loss matches Qiskit's `SVCLoss`.
- The kernel is a valid fidelity matrix: symmetric, unit diagonal, positive
  semi-definite.
- Queries are counted as defined, and $k = m$ reproduces the full loss exactly.
- The sampler draws class-balanced subsets, and does not reuse a point until
  its class is exhausted, as the paper's text describes.

**Inference.** Differences from the paper later in the notebook are not
explained by simulator, loss or counting errors.

**Remaining uncertainty.** The paper used Qiskit 0.44; the reference here is
Qiskit 2.6. The optimisers are tested separately against `qiskit_algorithms`
(`tests/test_optimizers.py`, identical trajectories).

**Claim impact.** None; these are component checks, not evidence for the
claim.
""")

# ---------------------------------------------------------------- section 5
md(r"""
## 5. Pipeline walkthrough: what a sub-kernel loss looks like

One run goes: load data → build the kernel → train $\theta$ on sub-kernels →
take $\theta_\text{stop}$ → build the full train/test kernel → fit an SVC and
evaluate it on the test set.

The settings below are the Coset / SPSA / HE configuration of experiment E4,
exactly as the sweeps used them.
""")

code(r"""
shown = {key: coset_cfg["kernel"][key] for key in ("backend", "feature_map", "num_qubits", "ansatz", "ansatz_reps", "init_scale")}
shown.update({key: coset_cfg["training"][key] for key in ("optimizer", "optimizer_options", "sampler", "switching", "loss_svc_c")})
shown.update({"evaluation.svc_c": coset_cfg["evaluation"]["svc_c"], "trainable parameters": gate_kernel.num_parameters})
pd.Series(shown, name="E4 settings").to_frame()
""")

md(r"""
Next, look at what the optimiser actually uses. SPSA moves $\theta$ along a
random direction $\Delta$ according to the sign and size of
$L(\theta + c\Delta) - L(\theta - c\Delta)$, with $c = 0.05$ as in App. A.

With sub-kernels, both evaluations use the same $k$ points (per-iteration
switching), so the question is: **how often does a sub-kernel difference point
the same way as the full-kernel difference?** At $\theta_\text{init}$, take
100 random SPSA directions and compare.
""")

code(r"""
rng = np.random.default_rng(1)
directions = [rng.choice([-1.0, 1.0], gate_kernel.num_parameters) for _ in range(100)]
perturbation = coset_cfg["training"]["optimizer_options"]["perturbation"]


def spsa_difference(points, point_labels, direction):
    plus = svc_dual_loss(gate_kernel.matrix(points, theta0 + perturbation * direction), point_labels, 1.0)
    minus = svc_dual_loss(gate_kernel.matrix(points, theta0 - perturbation * direction), point_labels, 1.0)
    return plus - minus


full_differences = np.array([spsa_difference(prepared, coset.train_labels, d) for d in directions])
signal = {}
for k in (4, 8, 16, 32):
    k_sampler = build_sampler("stratified_epoch", coset.train_labels, k, np.random.default_rng(2))
    sub_differences = []
    for direction in directions:
        subset = k_sampler.draw(1)[0]
        sub_differences.append(spsa_difference(prepared[subset], coset.train_labels[subset], direction))
    sub_differences = np.array(sub_differences)
    signal[k] = {"same sign as full kernel": np.mean(np.sign(sub_differences) == np.sign(full_differences)),
                 "correlation with full kernel": np.corrcoef(sub_differences, full_differences)[0, 1]}
signal = pd.DataFrame(signal).T

fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.bar([f"k = {k}" for k in signal.index], signal["same sign as full kernel"], color=SERIES_COLORS[0])
ax.axhline(0.5, color="grey", linestyle=":", label="coin flip")
ax.set_ylim(0, 1)
ax.set_ylabel("fraction of 100 SPSA directions")
ax.set_title("Coset, HE, θ_init: does the sub-kernel step point the right way?")
ax.legend()
plt.show()
signal.round(2)
""")

md(r"""
**Observation.** A $k = 4$ sub-kernel gives the right step direction no more
often than a coin flip (0.48). The agreement is about 0.65 at $k = 8$ and
$k = 16$, and about 0.9 at $k = 32$. With 100 directions the standard error is
about 0.05, so $k = 8$ and $k = 16$ are not separated here.

**Inference.** Below some $k$, the sub-kernel loss carries almost no
information about the full objective, so training cannot make progress.
Above it, each step is noisy but right on average, so training works given
enough iterations. That is the paper's C4: sub-kernels need more iterations.

The noise has a second effect. The stopping rule takes the *lowest recorded*
loss, which with small $k$ is often a lucky draw. That is why every run also
records the untrained kernel and the final iterate as controls (Section 9).

**Remaining uncertainty.** This is measured at $\theta_\text{init}$ only;
the signal can change along the trajectory.

**Claim impact.** This predicts that C1 fails at very small $k$. Section 7
tests that prediction.
""")

# ---------------------------------------------------------------- section 6
md(r"""
## 6. Small live experiment: rerun part of E4

This section reruns 12 of the 130 stored E4 runs (Coset, SPSA, HE ansatz):

- **cells:** $k \in \{96\ (\text{full}), 16, 8, 4\}$ with $s = 1$;
- **seeds:** 0, 1 and 2;
- **settings:** the paper's App. A settings (maxiter 400, learning rate 0.01,
  perturbation 0.05).

Each run starts from its stored `config_snapshot.json` and goes through the
same `lib.runner.train_and_evaluate` entry point that the sweep used. The live
metrics are then compared with the stored ones. This checks two things at
once: that the stored grid can be regenerated, and that runs are
deterministic given their seed.

Phase 3 snapshots predate the `kernel.backend` key, which was added in
Phase 4. All of them used the gate (statevector) kernel, so it is set
explicitly here.
""")

code(r"""
def rerun_stored(sweep_prefix: str, run_label: str) -> dict:
    stored_dir = next((sweep_dir(sweep_prefix) / "runs" / run_label).glob("run_*"))
    cfg = json.loads((stored_dir / "config_snapshot.json").read_text())
    cfg["kernel"].setdefault("backend", "statevector")
    cfg["data_root"] = str(DATA_ROOT)
    live_dir = LIVE_DIR / sweep_prefix / run_label
    live_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    train_and_evaluate(cfg, live_dir)
    elapsed = time.perf_counter() - started
    live = json.loads((live_dir / "metrics.json").read_text())
    stored = json.loads((stored_dir / "metrics.json").read_text())
    row = {"run": run_label, "wall_s": round(elapsed, 1)}
    for source, metrics in (("stored", stored), ("live", live)):
        row[f"{source}_roc_auc"] = metrics["evaluation"]["trained_at_stop"]["roc_auc"]
        row[f"{source}_queries_to_stop"] = metrics["training"]["queries_offdiag_to_stop"]
    row["stop_iteration"] = live["training"]["stop_iteration"]
    row["untrained_roc_auc"] = live["evaluation"]["untrained"]["roc_auc"]
    row["live_dir"] = live_dir
    return row


live_rows = [rerun_stored("e4_coset_spsa", f"HE_k{k}_s1_seed{seed}")
             for k in ("full", 16, 8, 4) for seed in (0, 1, 2)]
live = pd.DataFrame(live_rows)
live["identical"] = (live.stored_roc_auc == live.live_roc_auc) & (live.stored_queries_to_stop == live.live_queries_to_stop)
print("all 12 live runs identical to the stored runs:", bool(live.identical.all()),
      "| total wall time:", round(live.wall_s.sum()), "s")
live.drop(columns="live_dir")
""")

code(r"""
fig, ax = plt.subplots(figsize=(8, 4.2))
for slot, k in enumerate(("full", 16, 8, 4)):
    for seed in (0, 1, 2):
        row = live[live.run == f"HE_k{k}_s1_seed{seed}"].iloc[0]
        trajectory = pd.read_csv(row.live_dir / "trajectory_eval.csv")
        ax.plot(trajectory.cumulative_queries_offdiag, trajectory.roc_auc, color=SERIES_COLORS[slot],
                alpha=0.55, linewidth=1.4, label=f"k = {'96 (full)' if k == 'full' else k}" if seed == 0 else None)
        ax.scatter(row.live_queries_to_stop, row.live_roc_auc, color=SERIES_COLORS[slot],
                   marker=SERIES_MARKERS[slot], s=60, edgecolors="white", zorder=3)
ax.axhline(live.untrained_roc_auc.mean(), color="grey", linestyle=":", label="untrained kernel (mean of 3 seeds)")
ax.set_xscale("log")
ax.set_xlabel("cumulative training queries (s·k(k−1)/2 per loss evaluation)")
ax.set_ylabel("test ROC AUC along the trajectory")
ax.set_title("Live E4 runs (Coset, SPSA, HE, s = 1, seeds 0–2); markers = stopping point")
ax.legend(loc="lower right", fontsize=8)
plt.show()
""")

md(r"""
**Observation.**

- The live runs reproduce the stored runs exactly: same ROC AUC, same queries
  to stop.
- Sub-kernels with $k = 16$ and $8$ reach test ROC AUC 1.0 after one to two
  orders of magnitude fewer queries than the full kernel.
- With $k = 4$, runs stop at 0.59–0.84, each close to its own seed's
  untrained kernel (0.62–0.84).
- Along its trajectory, the full kernel's test AUC oscillates strongly
  (0.3–1.0). The lowest-loss stopping points happen to land on good iterates
  (0.98–1.0).

The test-AUC curves are evaluated offline every 20 iterations, for diagnosis
only. They are never used to choose the stopping point.

**Inference.** On Coset, moderate $k$ gives the paper's effect: the same
accuracy for far fewer queries. Very small $k$ does not train the kernel.

**Remaining uncertainty.** This is 3 seeds of one optimiser and one ansatz.
Sections 7–10 use all 5 seeds and every grid.

**Claim impact.** Consistent with C1 and C2 for $k \ge 8$, and against C1 for
$k = 4$.
""")

# ---------------------------------------------------------------- section 7
md(r"""
## 7. Headline reproduction result (stored runs, 5 seeds)

This section uses all 12 ZZ/Coset grids (E1–E6, both ansätze), each with 13
cells × 5 seeds. Every number is recomputed here from
`results/<grid>/grid_table.csv`, which `utils/aggregate_grid.py` wrote from the
runs' `metrics.json`.
""")

code(r"""
GATE_GRIDS = {"e1_zz_spsa": "ZZ SPSA", "e2_zz_adam": "ZZ ADAM", "e3_zz_gd": "ZZ GD",
              "e4_coset_spsa": "Coset SPSA", "e5_coset_adam": "Coset ADAM", "e6_coset_gd": "Coset GD"}
grid = pd.concat([pd.read_csv(RESULTS / name / "grid_table.csv").assign(grid=name) for name in GATE_GRIDS])
assert (grid.status == "COMPLETE").all() and (grid.completed_runs == grid.expected_runs).all()
trained = grid[grid.arm == "trained_at_stop"]
sub = trained[trained.k != "full"].copy()
sub["k_int"] = sub.k.astype(int)

paper = pd.concat([pd.read_csv(RESULTS / name / "paper_comparison.csv").assign(grid=name) for name in GATE_GRIDS])
rows = []
for name, label in GATE_GRIDS.items():
    for ansatz in ("HE", "RA"):
        full = trained[(trained.grid == name) & (trained.ansatz == ansatz) & (trained.k == "full")].iloc[0]
        cells = sub[(sub.grid == name) & (sub.ansatz == ansatz)]
        paper_cells = paper[(paper.grid == name) & (paper.ansatz == ansatz)]
        large = cells[cells.k_int >= 8]
        rows.append({
            "grid": f"{label} {ansatz}",
            "full ROC AUC (ours)": f"{full.roc_auc_mean:.3f} ± {full.roc_auc_std:.3f}",
            "full (paper)": paper_cells[paper_cells.k == "full"].paper_roc_auc.iloc[0],
            "sub-kernel cell means": f"{cells.roc_auc_mean.min():.3f}–{cells.roc_auc_mean.max():.3f}",
            "sub-kernel (paper)": f"{paper_cells[paper_cells.k != 'full'].paper_roc_auc.min():.3f}–{paper_cells[paper_cells.k != 'full'].paper_roc_auc.max():.3f}",
            "k≥8 equivalent": f"{(large.verdict_vs_full == 'equivalent').sum()}/{len(large)}",
            "k≥8 lower": f"{(large.direction_roc_auc == 'lower').sum()}/{len(large)}",
            "k=4 lower": f"{(cells[cells.k_int == 4].direction_roc_auc == 'lower').sum()}/3",
            "median speed-up range": f"{cells.speedup_median_paired.min():.1f}–{cells.speedup_median_paired.max():.0f}",
        })
headline = pd.DataFrame(rows)
large_all = sub[sub.k_int >= 8]
small_all = sub[sub.k_int == 4]
print(f"k >= 8: equivalent {(large_all.verdict_vs_full == 'equivalent').sum()}/{len(large_all)}, "
      f"reliably lower {(large_all.direction_roc_auc == 'lower').sum()}/{len(large_all)} | "
      f"k = 4: reliably lower {(small_all.direction_roc_auc == 'lower').sum()}/{len(small_all)} | "
      f"median speed-up > 1 in {(sub.speedup_median_paired > 1).sum()}/{len(sub)} cells")
headline
""")

code(r"""
# Individual seeds for E4 (Coset, SPSA): every run, next to the paper's single value.
e4_runs = pd.read_csv(sweep_dir("e4_coset_spsa") / "summary.csv")
e4_paper = paper[paper.grid == "e4_coset_spsa"]
order = ["full"] + [f"{k}/{s}" for k in (32, 16, 8, 4) for s in (1, 4, 8)]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for ax, ansatz in zip(axes, ("HE", "RA")):
    runs = e4_runs[e4_runs.ansatz == ansatz]
    for position, cell in enumerate(order):
        if cell == "full":
            mask, paper_mask = runs.subkernel_size == 96, e4_paper.k == "full"
        else:
            k, s = map(int, cell.split("/"))
            mask = (runs.subkernel_size == k) & (runs.num_subkernels == s)
            paper_mask = (e4_paper.k == str(k)) & (e4_paper.s == s)
        values = runs[mask].roc_auc.to_numpy()
        jitter = np.linspace(-0.15, 0.15, values.size)
        ax.scatter(position + jitter, values, color=SERIES_COLORS[0], s=18, alpha=0.8,
                   label="ours (5 seeds)" if position == 0 else None)
        ax.scatter(position, e4_paper[paper_mask & (e4_paper.ansatz == ansatz)].paper_roc_auc, marker="_",
                   color=SERIES_COLORS[1], s=300, linewidths=2.5, label="paper (1 run)" if position == 0 else None)
    ax.set_xticks(range(len(order)), order, rotation=60)
    ax.set_xlabel("k / s")
    ax.set_title(f"E4 Coset SPSA, {ansatz}")
axes[0].set_ylabel("test ROC AUC at stop")
axes[0].legend(loc="lower left")
plt.show()
""")

code(r"""
# Speed-ups: ours vs the paper's, per cell, all 8 grids (E7/E8 are substitute data).
all_grids = list(GATE_GRIDS) + ["e7_bracs_af_vs_d_spsa_pcam", "e8_bracs_nbu_vs_afd_spsa_pcam"]
speed = pd.concat([pd.read_csv(RESULTS / name / "paper_comparison.csv").assign(grid=name) for name in all_grids])
speed = speed[speed.k != "full"]
fig, ax = plt.subplots(figsize=(5.6, 5))
for slot, (subset, label) in enumerate(((speed[speed.grid.str.startswith(("e1", "e2", "e3"))], "ZZ"),
                                        (speed[speed.grid.str.startswith(("e4", "e5", "e6"))], "Coset"),
                                        (speed[speed.grid.str.startswith(("e7", "e8"))], "PCam (substitute), SPSA"))):
    ax.scatter(subset.paper_speedup.clip(lower=0.05), subset.speedup, color=SERIES_COLORS[slot],
               marker=SERIES_MARKERS[slot], s=24, alpha=0.75, label=label)
limits = [0.05, 3e5]
ax.plot(limits, limits, color="grey", linestyle="--", linewidth=1, label="equal")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(limits); ax.set_ylim(limits)
ax.set_xlabel("paper speed-up (its own, undefined query convention)")
ax.set_ylabel("our speed-up (mean ratio, s·k(k−1)/2)")
ax.set_title("Query speed-up per (k, s) cell")
ax.legend(fontsize=8)
plt.show()
""")

md(r"""
**Observation.**

- **Full kernels reproduce the paper:** ZZ 0.997–1.000 against 0.98; Coset
  0.994–1.000 against 1.0. The exception is ZZ ADAM, which varies a lot across
  seeds.
- **Sub-kernels with $k \ge 8$:** cell means are 0.94–1.00 on ZZ/Coset.
  - Only 2 of 108 cells are reliably *below* the full kernel.
  - But only 48 of 108 are formally *equivalent* within ±0.02. With 32 test
    points, the confidence intervals are often too wide to show equivalence.
- **$k = 4$:** reliably worse in 16 of 36 cells.
- **Speed-ups:**
  - ZZ/Coset speed-ups follow the paper's diagonal.
  - PCam speed-ups are 30–100× above it. The paper's BRACS query column follows
    a different, internally inconsistent convention (gap G1 in `LOG.md`).
  - Speed-up exceeds 1 in most cells. It falls below 1 only for the largest
    sub-kernel budgets ($s \cdot k \ge 128$), in our runs and in the paper.
- **Coset k ≤ 8:** the paper's large drops (down to 0.49) are not reproduced.

**Inference.** The query saving (C2) reproduces strongly. "Comparable
accuracy" (C1) holds as "not worse" for $k \ge 8$, but is only sometimes
*shown* equivalent, and it fails at $k = 4$. Both arms are read at the
hindsight checkpoint; Section 12 qualifies this.

**Remaining uncertainty.**

- The paper reports one run per cell with no spread, so cell-by-cell
  differences cannot be tested against it.
- The Coset k ≤ 8 drops match our runs read at the paper's shorter implied
  training (≤ 150 iterations, `results/gap_diagnosis/`), but that is an
  inference from query arithmetic.

**Claim impact.** C2 reproduced. C1 partially reproduced: weakened at small
$k$ and by the equivalence criterion.
""")

# ---------------------------------------------------------------- section 8
md(r"""
## 8. Fair baseline comparison

**What the paper claims an advantage on:** training cost (circuit queries) at
equal accuracy. Its baseline, **B1 full-kernel QKA**, differs from the method
only in $k$ and $s$. That makes it the right control for C1 and C2, and it is
reproduced in every grid.

The **strong conventional baseline** is **B5, a classical kernel SVC**. It
follows the paper's "best classical kernel" protocol: linear, polynomial or
RBF kernel, with $C$ and $\gamma$ grid-searched on a validation split. It is
context for C6, not a test of C1–C2.

How fair each comparison is, dimension by dimension:

| Dimension | B1 full-kernel QKA vs sub-kernel QKA | B5 classical SVC vs QKA |
|---|---|---|
| Information and inputs | Matched: same features, split, feature map, ansatz | Matched: same features and splits |
| Parameter count | Matched: same circuit (8–80 parameters) | Not matched; kernel SVMs have no comparable count |
| Training data | Matched: same $m$; sub-kernels see $k$ points per step | Matched: same training set |
| Optimisation steps | Matched: same optimiser, maxiter and stopping rule | Not applicable (convex SVC fit) |
| Tuning budget | Matched: no tuning; App. A settings for both | **Not matched:** B5 searches kernel, $C$, $\gamma$ (up to 90 configurations); QKA selects only $C$ (PCam) or uses $C = 1$ |
| Compute and wall time | Not matched by design: compute is the quantity compared | Not matched; B5 is classical CPU time |
| Evaluation protocol | Matched: same test set, metric and seeds | Matched |
""")

code(r"""
summary = pd.read_csv(RESULTS / "statistics_summary.csv")
baseline_rows = []
# The two PCam rows are one task (PCam tumour vs no tumour) at two sample sizes; the
# names are the BRACS configs they stand in for.
for dataset, label in (("zz", "ZZ"), ("coset", "Coset"), ("bracs_af_vs_d", "PCam m = 1,566 (AF vs D config)"),
                       ("bracs_nbu_vs_afd", "PCam m = 2,796 (NBU vs AFD config)")):
    for _, row in summary[(summary.dataset == dataset) & (summary.optimizer == "SPSA")].iterrows():
        baseline_rows.append({"dataset": label, "ansatz": row.ansatz, "scope": row.label,
                              "B1 full-kernel QKA": row.full_roc_auc, "sub-kernel cell means": row.sub_roc_auc_cell_means,
                              "B2 untrained": row.untrained_roc_auc, "B4 feature map only": row.feature_map_only_roc_auc,
                              "B5 classical SVC": row.classical_b5_roc_auc.split(" (")[0]})
baselines = pd.DataFrame(baseline_rows)

b5_seeds = {}
for dataset in ("zz", "coset", "bracs_af_vs_d_pcam", "bracs_nbu_vs_afd_pcam"):
    runs = pd.read_csv(sweep_dir(f"b5_{dataset}_classical") / "summary.csv")
    assert (runs.status == "COMPLETED").all() and len(runs) == 5
    b5_seeds[dataset] = ", ".join(f"{value:.3f}" for value in runs.roc_auc)
print("B5 per seed (test ROC AUC):", json.dumps(b5_seeds, indent=1))
baselines
""")

md(r"""
**Observation.**

- On ZZ and Coset, trained QKA (0.99–1.00) beats B5 (0.82 and 0.94).
- At both PCam sample sizes (one task, Section 12), B1, the sub-kernels, the
  untrained kernel, the feature map alone and B5 all lie within about 0.02
  ROC AUC.

**Inference.**

- The ZZ/Coset gap is built into the datasets: their labels were generated by
  quantum feature maps, so a quantum kernel should fit them. It is not evidence
  of a quantum advantage, and neither the paper nor this reproduction claims
  one.
- On PCam, training makes no measurable difference, so this task cannot test
  whether sub-sampled training learns anything.

**Remaining uncertainty.** BRACS features, the GNN baseline and PEGASOS QKA
were not available or not specified, so the paper's C6 comparison cannot be
run.

**Claim impact.** C6 is unresolved. The B1 comparison for C1 and C2 is fair on
every dimension except compute, which is the quantity under test.
""")

# ---------------------------------------------------------------- section 9
md(r"""
## 9. Controls and ablations

Each control tests a credible alternative explanation for "sub-kernels keep
the accuracy":

| Control | Alternative explanation it tests |
|---|---|
| **B3, query-matched full kernel** | Would the full kernel, trained for the same number of queries, do just as well? |
| **B2, untrained kernel** ($\theta_\text{init}$) | Is training irrelevant, so any $\theta$ scores the same? |
| **B4, feature map only** | Is the trainable layer needed at all? |
| **Final iterate** | Does the lowest-loss stopping rule matter? |
| **Code-variant sampler** | Does the paper-vs-code sampling difference change the result? |
| **Full-kernel loss at $\theta_\text{stop}$** | Did sub-kernel training lower the *real* objective? |
""")

code(r"""
matched = pd.concat([pd.read_csv(RESULTS / name / "query_matched_control.csv").assign(grid=name) for name in GATE_GRIDS])
ahead = (matched.paired_difference_mean > 0).sum()
tied = (matched.paired_difference_mean == 0).sum()
print(f"B3: sub-kernel strictly ahead in {ahead}/{len(matched)} cells, tied in {tied}, "
      f"match or beat in {ahead + tied}/{len(matched)}")

controls = grid[grid.arm.isin(["untrained", "feature_map_only"])].pivot_table(
    index=["grid", "ansatz"], columns="arm", values="roc_auc_mean")
controls["B1 full kernel"] = trained[trained.k == "full"].set_index(["grid", "ansatz"]).roc_auc_mean
controls["training gain (B1 − B2)"] = controls["B1 full kernel"] - controls["untrained"]
controls.round(3)
""")

code(r"""
e4_final = e4_runs.assign(cell=np.where(e4_runs.subkernel_size == 96, "full", e4_runs.subkernel_size.astype(str)))
final_vs_stop = e4_final.groupby(["ansatz", "cell"])[["roc_auc", "final_roc_auc", "untrained_roc_auc"]].mean().round(3)

variant = pd.read_csv(RESULTS / "e4_coset_spsa_code_variant" / "grid_table.csv")
variant = variant[variant.arm == "trained_at_stop"].astype({"k": str}).set_index(["ansatz", "k", "s"]).roc_auc_mean
paper_text = trained[trained.grid == "e4_coset_spsa"].astype({"k": str}).set_index(["ansatz", "k", "s"]).roc_auc_mean
ablation = pd.DataFrame({"paper-text sampler (E4)": paper_text, "authors' code sampler": variant}).dropna()
print("Final iterate vs lowest-loss stop (E4, mean of 5 seeds; s pooled):")
display(final_vs_stop)
print("Sampler ablation, E4 ROC AUC by cell (the code variant ran sub-kernel cells only):")
ablation["difference"] = ablation["authors' code sampler"] - ablation["paper-text sampler (E4)"]
ablation.round(3)
""")

code(r"""
gate_loss = pd.read_csv(RESULTS / "e4_coset_spsa" / "full_kernel_loss.csv")
fig, ax = plt.subplots(figsize=(7, 3.6))
for slot, ansatz in enumerate(("HE", "RA")):
    rows = gate_loss[(gate_loss.ansatz == ansatz) & (gate_loss.s == 1)]
    ax.plot(rows.k.astype(str), rows.full_loss_stop, marker=SERIES_MARKERS[slot], color=SERIES_COLORS[slot],
            label=f"{ansatz}: full-kernel loss at θ_stop")
    ax.axhline(rows.full_loss_init.iloc[0], color=SERIES_COLORS[slot], linestyle=":", label=f"{ansatz}: at θ_init")
ax.set_xlabel("sub-kernel size k (s = 1)")
ax.set_ylabel("full-kernel SVC dual loss (m = 96)")
ax.set_title("E4 Coset SPSA: does sub-kernel training lower the real objective?")
ax.legend(fontsize=8)
plt.show()
""")

md(r"""
**Observation.**

- **B3:** sub-kernels match or beat the query-matched full kernel in 138 of
  144 cells: 117 strictly, 21 tied at ROC AUC ≈ 1.0. B3's budget is the
  sub-kernel's query count to its hindsight stop, not its executed cost.
- **B2:** training matters on Coset, raising the untrained kernel's 0.73–0.89
  to 0.99–1.00. It matters less on ZZ, where the untrained kernel is already
  0.93–0.95.
- **B4:** the feature map alone scores 1.0 on ZZ, since the labels come from
  that map, and 0.82 on Coset.
- **Final iterate:** identical to the stopping point for $k \ge 8$. For the
  HE full kernel, the final iterate falls to 0.59 against 0.99 at the stop:
  SPSA drifts after its best point. For $k = 4$, it is slightly higher than at
  the stop.
- **Sampler:** the authors' code sampler (cycled draws, new sub-kernels at
  every evaluation) gives the same result for $k \ge 8$ (all cells within
  0.015). At $k = 4$, its HE cells score 0.08–0.15 higher (0.82–0.92), still
  below the full kernel; its RA cells differ by −0.02 to +0.05.
- **Full-kernel loss:** with $k \ge 8$, sub-kernel training lowers the
  full-kernel loss from about 40 to 4–9, as far as or further than full-kernel
  training does by its stopping point. With $k = 4$ it barely moves.

**Inference.**

- The query saving is real. "For the same budget, the full kernel does worse"
  holds only under the hindsight checkpoint. The full-kernel SPSA trajectories
  drift after their best point (see the final iterate above and Section 12), so
  accuracy at an equal executed budget is unresolved.
- The accuracy of $k \ge 8$ sub-kernels comes from real optimisation of the
  full objective, not from a good starting point.
- $k = 4$ fails because its loss estimate is too noisy to optimise (compare
  Section 5).

**Remaining uncertainty.** The B3 checkpoints are taken every 20 iterations,
which slightly favours sub-kernels (`results/fair_comparison.md`). B3 also
inherits the hindsight checkpoint and the full-kernel instability (Section 12).

**Claim impact.** The query saving (C2) survives. Whether sub-kernels keep
accuracy at an equal executed budget is unresolved (Section 12). C1 survives
on Coset for $k \ge 8$, at the hindsight checkpoint.
""")

# ---------------------------------------------------------------- section 10
md(r"""
## 10. Robustness and uncertainty

The paper reports one run per cell. This section shows the spread that a
single run hides, then tests C3 (independence of $m$), the substitute data, and
wall-clock time.
""")

code(r"""
forest = sub[sub.grid == "e4_coset_spsa"].copy()
bounds = forest.delta_roc_auc_ci.str.strip("[]").str.split(",", expand=True).astype(float)
forest["low"], forest["high"] = bounds[0], bounds[1]
forest = forest.sort_values(["ansatz", "k_int", "s"], ascending=[True, False, True]).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7, 6))
for position, row in forest.iterrows():
    color = SERIES_COLORS[0] if row.ansatz == "HE" else SERIES_COLORS[1]
    ax.plot([row.low, row.high], [position, position], color=color, linewidth=2)
    ax.scatter(row.delta_roc_auc, position, color=color, s=20, zorder=3)
ax.axvspan(-0.02, 0.02, color="grey", alpha=0.15, label="±0.02 equivalence margin")
ax.axvline(0, color="grey", linewidth=1)
ax.set_yticks(range(len(forest)), [f"{r.ansatz} k={r.k} s={r.s}" for r in forest.itertuples()], fontsize=7)
ax.set_xlabel("sub-kernel minus full kernel, test ROC AUC (paired 95 % bootstrap CI)")
ax.set_title("E4 Coset SPSA: uncertainty per cell (5 seeds × 32 test points)")
ax.legend(loc="lower left", fontsize=8)
plt.show()
""")

code(r"""
scaling = pd.read_csv(RESULTS / "c3_scaling_zz_spsa" / "grid_table.csv")
scaling = scaling[(scaling.arm == "trained_at_stop") & (scaling.ansatz == "HE")]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for slot, (k, s) in enumerate((("full", 1), ("16", 1), ("16", 4))):
    rows = scaling[(scaling.k == k) & (scaling.s == s)].sort_values("m")
    label = "full kernel" if k == "full" else f"k = {k}, s = {s}"
    axes[0].plot(rows.m, rows.queries_to_stop_mean, marker=SERIES_MARKERS[slot], color=SERIES_COLORS[slot], label=label)
    axes[1].errorbar(rows.m, rows.roc_auc_mean, yerr=rows.roc_auc_std, marker=SERIES_MARKERS[slot],
                     color=SERIES_COLORS[slot], capsize=3, label=label)
axes[0].set_xscale("log", base=2); axes[0].set_yscale("log")
axes[0].set_xlabel("training set size m"); axes[0].set_ylabel("queries to stop (mean of 5 seeds)")
axes[1].set_xscale("log", base=2); axes[1].set_ylim(0.9, 1.005)
axes[1].set_xlabel("training set size m"); axes[1].set_ylabel("test ROC AUC (mean ± std)")
axes[0].legend(fontsize=8); fig.suptitle("C3 substitute: ZZ, SPSA, HE, m = 96 → 1,536 (synthetic scaling test)")
plt.show()
full_q = scaling[scaling.k == "full"].set_index("m").queries_to_stop_mean.sort_index()
sub_q = scaling[(scaling.k == "16") & (scaling.s == 1)].set_index("m").queries_to_stop_mean.sort_index()
print(f"m ×{full_q.index.max() // full_q.index.min()}: full-kernel queries ×{full_q.iloc[-1] / full_q.iloc[0]:.0f}, "
      f"k = 16 (s = 1) queries ×{sub_q.iloc[-1] / sub_q.iloc[0]:.2f} (endpoints), ×{sub_q.max() / sub_q.min():.2f} (max/min)")
""")

code(r"""
fair = pd.read_csv(RESULTS / "fair_comparison.csv")
timing = fair[fair.system.isin(["sub-kernel QKA, k ≥ 8", "B1 full-kernel QKA"]) & fair.grid.str.match(r"e[1-8]_")]
timing = timing.pivot_table(index="grid", columns="system", values="wall_clock_s", aggfunc="first")
timing.columns = ["B1 full-kernel run (median s)", "sub-kernel run, k ≥ 8 (median s)"]
timing = timing.apply(lambda column: column.str.split(" ").str[0].astype(float))
timing["ratio full / sub"] = timing.iloc[:, 0] / timing.iloc[:, 1]
timing.round(1)
""")

md(r"""
**Observation.**

- **Uncertainty**, on E4:
  - **RA $k \ge 8$:** every seed scores 1.0 for both methods, so the
    intervals have zero width and the cells count as equivalent. A zero-width
    interval records "no observed difference at the ceiling"; it is not an
    uncertainty estimate (Section 12).
  - **HE $k \ge 8$:** the intervals cross the margin on the *upper* side.
    Sub-kernels score 1.0, while one full-kernel seed scores 0.976. A CI that
    crosses the margin counts as "not shown equivalent", even when the
    sub-kernel is better.
  - **$k = 4$:** the intervals lie below zero.

  This mix is why only 48 of 108 cells are shown equivalent, while just 2 are
  reliably lower.
- **C3:** as $m$ grows ×16, full-kernel queries to stop grow ×194, while
  $k = 16$ queries stay almost flat and accuracy is unchanged.
- **Wall-clock:** at $m = 96$, sub-kernel runs are no faster than full-kernel
  runs, because the final full-kernel evaluation and extra iterations dominate.
  At $m = 1{,}566$–$2{,}796$ (PCam), they are about 40–130× faster.

**Inference.**

- The paper's single values cannot carry the precision its tables suggest:
  with 32 test points, differences of 0.005–0.01 are within one test error.
- The equivalence rule is strict on purpose. It does not credit a sub-kernel
  for scoring *higher* than an unstable full kernel. The query
saving scales as C3 claims, and it turns into time savings only for large $m$.

**Remaining uncertainty.**

- C3 is tested on synthetic ZZ data, not on BRACS.
- Wall-clock runs shared a 10-core CPU, so timings are indicative only.

**Claim impact.** C3 is supported on a substitute test. C1's "comparable
accuracy" needs larger test sets to be shown, not just to be plausible.
""")

# ---------------------------------------------------------------- section 11
md(r"""
## 11. Photonic assessment: a MerLin extension

**Label: `MerLin adaptation`, simulated.** This is not part of reproducing the
paper.

The paper contributes a *training procedure*, and that procedure needs only a
trainable fidelity kernel. A photonic version keeps everything else
unchanged: the data, splits, seeds, optimisers, $k$/$s$ grids, stopping rule,
query counting and controls. It replaces the qubit kernel with:

$$|\psi(x;\theta)\rangle = P_2(x)\,W_1\,P_1(x)\,W_0\,V(\theta)\,|s\rangle,
\qquad K(x,x') = |\langle\psi(x)|\psi(x')\rangle|^2 ,$$

where:

- $V(\theta)$ is a trainable rectangular MZI mesh, the analogue of the
  ansatz, applied before the encoding as in the paper;
- $W_0$, $W_1$ are fixed meshes with seeded random phases;
- $P_1$, $P_2$ are phase shifters carrying the features;
- $|s\rangle$ has $n$ photons on the even modes.

The kernel equals the probability that ideal threshold detectors click on
exactly the input modes of $U(x')^\dagger U(x)$, so no postselection is needed
without loss.

It is computed from MerLin `QuantumLayer` Fock-space amplitudes
(`ComputationSpace.FOCK`). MerLin's own `FidelityKernel` is not used. It
computes $|\langle s|U(x)U(x')^\dagger|s\rangle|^2$, not the
$|\langle s|U(x')^\dagger U(x)|s\rangle|^2$ its docstring states (a
documentation-versus-implementation mismatch, reported to the MerLin team).

| Dataset | Modes | Photons | Fock dim | Mesh parameters (gate HE / RA) |
|---|---:|---:|---:|---|
| ZZ | 4 | 2 | 10 | 12 (16 / 8) |
| Coset | 7 | 4 | 210 | 42 (56 / 28) |
| PCam | 10 | 5 | 2,002 | 90 (80 / 40) |

First, a known-answer check against an independent Perceval computation.
""")

code(r"""
import perceval as pcvl

merlin_cfg = experiment_config("coset_spsa_merlin")
photonic_kernel, _, _ = _build_kernels(merlin_cfg["kernel"], _complex_dtype(merlin_cfg))
points = coset.train_features[:4]
prepared_points = photonic_kernel.prepare(points)
theta_mesh = np.random.default_rng(7).uniform(0, 2 * np.pi, photonic_kernel.num_parameters)
ours = photonic_kernel.matrix(prepared_points, theta_mesh)

# Reference: Perceval unitaries of the same builder circuit, and the SLOS amplitude of the
# input state through the inversion circuit U(x')^dagger U(x).
circuit = photonic_kernel._builder().to_pcvl_circuit()
names = [parameter.name for parameter in circuit.get_parameters()]
theta_names = [name for name in names if name.startswith("theta")]
input_names = [name for name in names if name.startswith("enc")]
for name, value in zip(theta_names, theta_mesh, strict=True):
    circuit.param(name).set_value(float(value) % (2 * np.pi))
unitaries = []
for row in prepared_points:
    for name, value in zip(input_names, row, strict=True):
        circuit.param(name).set_value(float(value) % (2 * np.pi))
    unitaries.append(np.array(circuit.compute_unitary()))
backend = pcvl.BackendFactory.get_backend("SLOS")
input_state = pcvl.BasicState(photonic_kernel.input_state)
reference = np.zeros((4, 4))
for i, j in np.ndindex(4, 4):
    backend.set_circuit(pcvl.Unitary(pcvl.Matrix(unitaries[j].conj().T @ unitaries[i])))
    backend.set_input_state(input_state)
    reference[i, j] = abs(backend.prob_amplitude(input_state)) ** 2
print(f"photonic layout: {photonic_kernel.num_modes} modes, {photonic_kernel.num_photons} photons, "
      f"input {photonic_kernel.input_state}, Fock dim {photonic_kernel.fock_dimension}, "
      f"{photonic_kernel.num_parameters} mesh parameters")
print("max |MerLin kernel − Perceval reference| =", np.abs(ours - reference).max())
""")

code(r"""
# Live: rerun two stored photonic E4 runs (full kernel and k = 8, s = 1; seed 0).
def rerun_stored_merlin(run_label: str) -> dict:
    stored_dir = next((sweep_dir("m4_coset_spsa_merlin") / "runs" / run_label).glob("run_*"))
    cfg = json.loads((stored_dir / "config_snapshot.json").read_text())
    cfg["data_root"] = str(DATA_ROOT)
    live_dir = LIVE_DIR / "m4_coset_spsa_merlin" / run_label
    live_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    train_and_evaluate(cfg, live_dir)
    live_metrics = json.loads((live_dir / "metrics.json").read_text())
    stored_metrics = json.loads((stored_dir / "metrics.json").read_text())
    return {"run": run_label, "wall_s": round(time.perf_counter() - started, 1),
            "stored_roc_auc": stored_metrics["evaluation"]["trained_at_stop"]["roc_auc"],
            "live_roc_auc": live_metrics["evaluation"]["trained_at_stop"]["roc_auc"],
            "abs_diff": abs(stored_metrics["evaluation"]["trained_at_stop"]["roc_auc"]
                            - live_metrics["evaluation"]["trained_at_stop"]["roc_auc"]),
            "untrained_roc_auc": live_metrics["evaluation"]["untrained"]["roc_auc"],
            "queries_to_stop": live_metrics["training"]["queries_offdiag_to_stop"]}


pd.DataFrame([rerun_stored_merlin(label) for label in ("mesh_kfull_s1_seed0", "mesh_k8_s1_seed0")])
""")

code(r"""
photonic = pd.read_csv(RESULTS / "merlin_vs_gate.csv")
display(photonic[["merlin_sweep", "merlin_full_roc_auc", "gate_full_roc_auc", "merlin_untrained_roc_auc",
                  "gate_untrained_roc_auc", "merlin_sub_roc_auc_range", "merlin_equivalent",
                  "merlin_min_speedup", "merlin_max_speedup", "outcome"]])

merlin_loss = pd.read_csv(RESULTS / "m4_coset_spsa_merlin" / "full_kernel_loss.csv")
fig, ax = plt.subplots(figsize=(7, 3.6))
for slot, (table, label) in enumerate(((gate_loss[gate_loss.ansatz == "HE"], "gate HE"),
                                       (gate_loss[gate_loss.ansatz == "RA"], "gate RA"),
                                       (merlin_loss, "MerLin mesh"))):
    rows = table[table.s == 1]
    ax.plot(rows.k.astype(str), rows.full_loss_stop / rows.full_loss_init, marker=SERIES_MARKERS[slot],
            color=SERIES_COLORS[slot], label=label)
ax.set_xlabel("sub-kernel size k (s = 1)")
ax.set_ylabel("full-kernel loss at θ_stop / at θ_init")
ax.set_title("Coset SPSA: how far each kernel's real objective falls")
ax.legend(fontsize=8)
plt.show()
merlin_loss[merlin_loss.s == 1]
""")

md(r"""
**Observation.**

- The MerLin kernel matches the Perceval reference to about 1e-15, and the
  live photonic reruns reproduce the stored ones.
- **Query savings carry over** in every photonic grid. The speed-ups are of
  the same order as the gate grids.
- **ZZ:** the photonic kernel scores about 0.77, and training does not help
  (untrained 0.76). It is a different feature map from the one that generated
  the labels.
- **PCam:** gate and photonic kernels behave the same, and nothing is learned.
- **Coset**, the one task where the photonic kernel starts at chance
  (untrained 0.49) and must be trained:
  - the full kernel reaches 0.81–1.00;
  - $k = 32$ reaches 0.56–0.96;
  - sub-kernels with $k \le 16$ mostly stay near chance (0.47–0.58). The
    exceptions are a few ADAM cells and SPSA $k = 16$, $s = 1$, which reach
    0.70–0.87;
  - in SPSA with $s = 1$ (figure), the full-kernel loss at $k \le 16$ barely
    falls (ratio 0.95–1.0), whereas gate sub-kernels cut it by a factor of
    5–10.

**Inference.** Sub-kernel training keeps its query saving on photonic
hardware models. Its accuracy depends on how much alignment the kernel needs:
when a lot is needed, small sub-kernels give too weak a signal to make
progress. This is the hardest test of C1 in the reproduction.

**Remaining uncertainty.**

- One photonic layout was used, fixed before any run and not tuned.
- The simulation is lossless and analytic (no shots).
- PCam ADAM/GD were not run photonically.

**Claim impact (extension).**

- C2 and C3 hold photonically.
- C1 holds only where little alignment is needed; it is **contradicted** on
  photonic Coset for most $k \le 16$ cells.
""")

# ---------------------------------------------------------------- section 12
md(r"""
## 12. Post-audit corrections (2026-12-09)

An adversarial review after the handoff found problems in how Sections 7–10
read the results. No run was repeated. The cell below recomputes the evidence
from stored artifacts: sweep summaries, iteration logs, grid tables, the PCam
feature cache and the sweeps' recorded code fingerprints. It does no training.
`LOG.md`, "Post-handoff audit corrections — 2026-12-09", has the full record.
""")

code(r"""
import hashlib
from lib.data import DATA_STREAM, _balanced_sample
from run_sweep import FINGERPRINT_GLOBS, code_fingerprint

# (a) The two PCam configs: same pools, same label, different sample sizes.
pcam = {name: experiment_config(f"bracs_{name}_spsa_pcam")["dataset"] for name in ("af_vs_d", "nbu_vs_afd")}
assert pcam["af_vs_d"]["features_path"] == pcam["nbu_vs_afd"]["features_path"]
cache = np.load(DATA_ROOT / pcam["af_vs_d"]["features_path"])
overlap_rows = []
for seed in range(5):
    drawn = {}
    for name, dataset in pcam.items():
        rng = np.random.default_rng([seed, DATA_STREAM])  # the draw order of lib.data.load_pcam
        drawn[name] = (_balanced_sample(cache["train_labels"], int(dataset["num_train"]), rng),
                       _balanced_sample(cache["test_labels"], int(dataset["num_test"]), rng))
    overlap_rows.append({"seed": seed,
                         "shared train points": np.intersect1d(drawn["af_vs_d"][0], drawn["nbu_vs_afd"][0]).size,
                         "shared test points": np.intersect1d(drawn["af_vs_d"][1], drawn["nbu_vs_afd"][1]).size})
expected_train = 1566 * 2796 / cache["train_labels"].size
expected_test = 275 * 524 / cache["test_labels"].size
print(f"PCam pools: train {cache['train_labels'].size} (labels {np.bincount(cache['train_labels'])}), "
      f"test {cache['test_labels'].size}; one feature file, one binary label")
print(pd.DataFrame(overlap_rows).to_string(index=False))
print(f"expected under independent random draws: train ≈ {expected_train:.0f}, test ≈ {expected_test:.0f}")

# (b) C1: how many 'equivalent' cells have a zero-width interval at the ceiling.
equivalent = large_all[large_all.verdict_vs_full == "equivalent"]
ci = equivalent.delta_roc_auc_ci.str.strip("[]").str.split(",", expand=True).astype(float)
degenerate = (ci[0] == 0) & (ci[1] == 0)
print(f"\nC1: {degenerate.sum()} of {len(equivalent)} 'equivalent' k >= 8 cells have a ROC AUC CI of exactly [0, 0]; "
      f"by grid: {equivalent[degenerate.to_numpy()].groupby('grid').size().to_dict()}")

# (c) C2: speed-up to the hindsight stop vs on executed training cost (E1–E6, per-seed pairing).
final_kernel_queries = 96 * 95 // 2 + 96 * 32  # train m(m-1)/2 + test m * m_test, same for both arms
speedups = []
for name in GATE_GRIDS:
    runs = pd.read_csv(sweep_dir(name) / "summary.csv")
    runs["k"] = np.where(runs.subkernel_size == runs.num_train, "full", runs.subkernel_size.astype(str))
    full = runs[runs.k == "full"].set_index(["ansatz", "seed"])
    for row in runs[runs.k != "full"].itertuples():
        reference = full.loc[(row.ansatz, row.seed)]
        speedups.append({"grid": name, "ansatz": row.ansatz, "k": row.k, "s": row.num_subkernels,
                         "to stop": reference.queries_offdiag_to_stop / row.queries_offdiag_to_stop,
                         "executed": reference.queries_offdiag_total / row.queries_offdiag_total,
                         "executed + final kernels": (reference.queries_offdiag_total + final_kernel_queries)
                                                     / (row.queries_offdiag_total + final_kernel_queries)})
cell_speedups = pd.DataFrame(speedups).groupby(["grid", "ansatz", "k", "s"]).median()
print("\nC2: median over 144 cells of the per-cell median speed-up, and cells with speed-up > 1:")
print(pd.DataFrame({"median": cell_speedups.median(), "cells > 1": (cell_speedups > 1).sum()}).round(1).to_string())

# (d) Full-kernel SPSA trajectories: is the loss late in the run above the first recorded loss?
unstable = []
for name in ("e1_zz_spsa", "e4_coset_spsa"):
    sweep = sweep_dir(name)
    runs = pd.read_csv(sweep / "summary.csv")
    for row in runs[runs.subkernel_size == runs.num_train].itertuples():
        losses = pd.read_csv(sweep / row.run_dir / "iterations.csv").loss.to_numpy()  # deterministic for k = m
        late = losses[-50:].mean()
        unstable.append({"above min + 10 % of the drop": late > losses.min() + 0.1 * (losses[0] - losses.min()),
                         "above the first loss": late > losses[0]})
unstable = pd.DataFrame(unstable)
print(f"\nFull-kernel SPSA runs (E1, E4): {unstable.iloc[:, 1].sum()}/{len(unstable)} have a last-50 mean "
      f"loss above the first recorded loss; {unstable.iloc[:, 0].sum()}/{len(unstable)} fail the specified "
      f"stability criterion (last-50 mean within min + 10 % × (first − min))")

# (e) Code provenance: recorded fingerprint per sweep vs the current code.
recorded = pd.DataFrame([{"sweep": path.parent.name.rsplit("_2026", 1)[0],
                          **json.loads(path.read_text())["code"]}
                         for path in sorted(OUTDIR.glob("sweep_*/sweep_status.json")) if "smoke" not in path.parent.name])
recorded = recorded.groupby(["paper_code_sha256", "paper_code_files"]).sweep.apply(lambda names: len(names)).reset_index(name="sweeps")
current_files = sorted(path for pattern in FINGERPRINT_GLOBS for path in PAPER_DIR.glob(pattern))
without_merlin = [path for path in current_files if "merlin" not in path.name]
digest = hashlib.sha256()
for path in without_merlin:  # same procedure as run_sweep.code_fingerprint
    digest.update(str(path.relative_to(PAPER_DIR)).encode()); digest.update(path.read_bytes())
current = code_fingerprint()
recorded["paper_code_sha256"] = recorded.paper_code_sha256.str[:12]
recorded["paper_code_files"] = recorded.paper_code_files.astype(int)
print("\nRecorded fingerprints:"); print(recorded.to_string(index=False))
print(f"current code: {current['paper_code_sha256'][:12]} over {current['paper_code_files']} files; "
      f"without the {len(current_files) - len(without_merlin)} MerLin files: {digest.hexdigest()[:12]} over {len(without_merlin)} files")
""")

md(r"""
**Observation.**

- **PCam is one task.** Both PCam configs draw from the same pools with the same
  label. Their samples overlap as much as independent random draws would.
  "AF vs D" and "NBU vs AFD" are BRACS config names only. E7/E8 (and m7/m8) are
  one task at two sample sizes.
- **C1:** 43 of the 48 "equivalent" cells have a zero-width interval, because
  both arms scored ROC AUC = 1 on every seed and test point.
- **C2:** the query saving holds whether costs are counted to the stopping point
  or as executed, but the two counts differ (median 17.7 vs 29.2).
- **Full-kernel SPSA:** 8/20 have a last-50 mean loss above the first recorded
  loss, and 17/20 fail the specified stability criterion.
- **Provenance:** the gate-based sweeps recorded a different code fingerprint
  from the current code, and so do the current files without the MerLin
  additions.

**Inference.**

- **Checkpoint:** every accuracy in Sections 7–10 is read at the lowest recorded
  loss. That is a hindsight rule, and for sub-kernels it compares losses
  measured on different random subsets.
- **B3:** combined with the unstable full-kernel trajectories, the 138/144
  result is not a fair comparison at an equal executed budget.
- **Degenerate intervals:** they come from valid runs, but they are not
  uncertainty estimates. With 5 seeds and no observed failure, a per-seed
  failure rate up to about 45 % is still consistent at 95 %.
- **Provenance:** at least one input to the fingerprint differs, either a file's
  content or the set of paths, assuming the same hashing procedure. Which one
  cannot be established. The live reruns in Section 6 show present
  reproducibility under the current code, not historical provenance.

**Remaining uncertainty.** The cause of the full-kernel instability (learning
rate, perturbation size or parameter count) is not established. A prospective
follow-up is recorded in `LOG.md`. It was designed after this audit and is not
preregistered. It compares the full kernel against k = 8 on Coset, HE, SPSA
under a 10⁶ training-query allowance. Both arms use symmetric learning-rate
tuning on validation data and the latest iterate within the allowance. It has
not been run.

**Claim impact.**

- **C2:** the query saving stands. Accuracy at an equal executed budget is
  unresolved.
- **C1:** stays partially supported, with most "equivalent" cells at the
  ceiling.
- **C3:** supported on the substitute for query cost.
- **PCam:** counts once.
""")

# ---------------------------------------------------------------- section 13
md(r"""
## 13. Conclusion

**Five separate questions:**

| Question | Answer | Evidence |
|---|---|---|
| Does the software execute? | Yes; live reruns are identical to stored runs | §4, §6, §11 |
| Does the method solve the task? | Yes for ZZ/Coset with $k \ge 8$; not for $k = 4$ | §6, §7, §9 |
| Does the paper's metric reproduce? | Full kernels and ZZ/Coset speed-ups yes; PCam values are not comparable (different data) | §7 |
| Does the paper's explanation survive controls? | Yes for query savings and for real loss reduction at $k \ge 8$; accuracy at an equal executed budget is unresolved | §9, §12 |
| Does the method beat a fair baseline? | Unresolved against the full kernel at an equal executed budget (hindsight checkpoint, unstable full kernel); no claim against classical methods (tie on real data) | §8, §9, §12 |

### 1. What reproduced

- **C2, query part:** sub-kernels need far fewer queries, both to the
  stopping point and in executed cost (§7, §12).
- **Full-kernel accuracy** on ZZ and Coset (§7).
- **Speed-up trend:** ZZ/Coset speed-ups follow the paper's (§7).
- **C3**, on a synthetic substitute: sub-kernel queries are flat in $m$, while
  full-kernel queries grow ×194 (§10). This covers query cost; accuracy is read
  at the hindsight checkpoint.

### 2. What did not reproduce

- **Equivalence for $k \ge 8$:** shown in only 48 of 108 cells within ±0.02
  ROC AUC (2 of 108 reliably lower) (§7, §10). 43 of the 48 are ceiling cells
  with zero-width intervals (§12).
- **$k = 4$:** reliably worse in 16 of 36 cells (§7).
- **The paper's Coset $k \le 8$ drops:** not reproduced. Ours are higher; a
  shorter training budget in the paper's runs is the likely cause (§7).
- **PCam speed-up magnitudes:** 30–100× above the paper's BRACS values. The
  paper's query column is internally inconsistent (§7).

### 3. What remains unresolved

- **C2, accuracy part:** whether sub-kernels match the full kernel at an equal
  executed budget. The handoff's 138/144 used a hindsight checkpoint and an
  unstable full-kernel trajectory (§9, §12).
- **Code provenance:** the gate-based sweeps' code fingerprint does not match
  the current code, and the historical source cannot be recovered (§12).
- **C6**, QKA against classical kernels, PEGASOS QKA and the GNN: on PCam,
  every kernel ties (§8).
- **C4/C5** (more iterations; generality): partial, as reported in `README.md`.

### 4. What was not attempted

- BRACS itself (features unavailable).
- PEGASOS QKA (underspecified).
- The ibm_nairobi hardware runs (device retired).
- A shot-noise or loss model.

### 5. Reproduction verdict

**Partially reproduced** (qualified after the 2026-12-09 audit). Large query
savings from sub-sampled kernel alignment are reproduced. Whether accuracy is
kept at an equal executed budget is unresolved, because both arms were read at
a hindsight checkpoint and the full-kernel SPSA trajectories are unstable. At
that checkpoint, the accuracy claim holds only as "not worse" for $k \ge 8$. It
is formally shown in under half of the cells, mostly at the ceiling, and fails
for $k = 4$. The query savings become time savings only for large training
sets.

### 6. Extension (photonic) verdict

**`MERLIN_IMPLEMENTATION`, simulation only.** The method transfers to a
photonic trainable kernel with the same query savings. But on the one task
that needs real alignment (Coset), sub-kernels with $k \le 16$ fail to train
the photonic kernel. Sub-kernel size should be chosen with the kernel's
required alignment in mind (§11).

### Limitations

- **Substitute data:** PCam replaces BRACS. The absolute values are not
  comparable, the task has no headroom for training, and both BRACS configs map
  to the same PCam task.
- **Checkpoint and cost:** every accuracy is read at the lowest recorded loss
  (hindsight), and "queries to stop" are a prefix of the executed cost (§12).
- **Reduced budgets:** PCam ADAM/GD use 3 seeds, and NBU vs AFD ADAM/GD use
  maxiter 100 instead of 400.
- **Small test sets:** 32 points limit how precisely equivalence can be shown.
- **Inferred settings:** ansatz depth, feature-map reps, $\theta_\text{init}$
  and splits follow Qiskit defaults or the authors' notebook.
- **Simulator:** our numpy simulator replaces Qiskit, which is tested
  equivalent (§4).
- **MerLin:** lossless, analytic simulation; one untuned layout.
- **Qualitative only:** C4 (loss curves) is supported qualitatively.

Full tables: `README.md` and `results/results_tables.md`. Decisions and
evidence trail: `LOG.md`. Reusable lessons: `INSIGHTS.md`.
""")


def main() -> int:
    notebook = nbformat.v4.new_notebook(cells=CELLS)
    notebook.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    notebook.metadata["language_info"] = {"name": "python"}
    nbformat.validate(notebook)
    nbformat.write(notebook, PAPER_DIR / "notebook.ipynb")
    print(f"wrote {PAPER_DIR / 'notebook.ipynb'} with {len(CELLS)} cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
