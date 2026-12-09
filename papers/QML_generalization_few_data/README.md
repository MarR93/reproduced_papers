# Generalization in Quantum Machine Learning from Few Training Data — Reproduction

> Status: reduced-size, partial reproduction of the QCNN (Fig. 2) and
> fixed-layout QFT-compiling (Figs. 3a, 4) experiments on regenerated
> synthetic data (ALPS validity level V4; the paper's own data are synthetic,
> see "Validity and confidence"), plus a simulation-only MerLin extension and
> a classical feature baseline. On the same training points, an MLP given six
> exact, hand-chosen local expectation values had a higher mean test accuracy
> than the QCNN in all ten settings tested; the difference is resolved in
> three. The documentation was corrected after an independent scientific
> audit (2026-12-09, `LOG.md` "Post-handoff scientific audit"); the final
> handoff audit after these corrections is recorded at the end of `LOG.md`.
> Full provenance is in `LOG.md`.

## Reference and Attribution

- Paper: Generalization in quantum machine learning from few training data
  (Nature Communications 13, 4919, 2022)
- Authors: Matthias C. Caro, Hsin-Yuan Huang, M. Cerezo, Kunal Sharma,
  Andrew Sornborger, Lukasz Cincio, Patrick J. Coles
- DOI: https://doi.org/10.1038/s41467-022-32550-3
- arXiv: https://arxiv.org/abs/2111.05292 (v2, 2022-09-05)
- Original repository: none linked on the arXiv abstract page. The QCNN
  architecture was inferred from the follow-up code of Gil-Fuster et al.
  (arXiv:2306.13461, Zenodo 10.5281/zenodo.10277124, CC-BY 4.0), used as a
  reference only.
- License and attribution notes: this reproduction is independent code; cite
  the original paper when using these results.

## Original Paper

The paper proves generalization bounds for quantum machine learning models
(QMLMs) built from parameterized quantum circuits. For a QMLM with `T`
trainable gates trained on `N` examples, the generalization error scales at
worst as `sqrt(T / N)`; if only `K` gates (with `K` much smaller than `T`)
change substantially during training, the bound improves to `sqrt(K / N)`.
Gates repeated `M` times (parameter sharing) cost only `log M`. The authors
illustrate this with numerics:

- **Quantum phase recognition** with a quantum convolutional neural network
  (QCNN) on ground states of a generalized cluster Hamiltonian (4 phases),
  trained on N = 5–30 points, at n = 8, 16, 32 qubits (Fig. 2). Metric: test
  accuracy and the train–test gap of the loss (Eq. 12).
- **Variational compiling** of the quantum Fourier transform (QFT) with the
  VAns structure search: the number of training states needed grows with n
  for computational-basis inputs but stays constant for Haar-random inputs
  (Fig. 3a); success rates vs N at n = 9 (Fig. 3b/c).
- **Near-solution compiling** at n = 10–40: two random MPS training states
  suffice, one does not (Fig. 4).

The paper claims no quantum advantage and reports no classical baseline.

## Reproduction Scope, Claims, and Deviations

Claims (IDs follow `LOG.md`, Claim Inventory): C1 gap ∈ O(√(T log T / N));
C2 shared gates cost log M; C3 gap ∈ O(√(K / N)); C4 VAns compiling; C5 QCNN
classifies the phases (Fig. 2a); C6 test tracks train more closely as N grows
(Fig. 2b); C7 same behaviour across n (Fig. 2c); C8 computational-basis N_min
grows with n (Fig. 3a); C9, C10 success vs N at n = 9 (Fig. 3b/c); C11 N = 2
suffices near the solution (Fig. 4); C12 Haar inputs need a constant number
of states (Fig. 3a).

Reproduced:

- **QCNN phase recognition (Fig. 2).**
  - Fig. 2a: n = 16, N = 30, all 10000 uniform test points.
  - Fig. 2b: n = 16, N ∈ {5, 8, 10, 25}, first 2000 test points.
  - Fig. 2c: n ∈ {8, 12, 16}, N ∈ {5, 14, 19}. n = 12 replaces the paper's
    n = 32, which needs MPS simulation; N = 5 at n = 16 comes from Fig. 2b.
  - An n = 8 minimal experiment (E1s, N ∈ {5, 10, 30}, 5 seeds) with three
    controls: unshared gates (T = 19), the SPSA optimizer, and the
    training-point boundary margin.
- **QFT compiling (Fig. 3a).**
  - The paper protocol from random gates at n = 3 (and n = 4 as a negative
    result).
  - A labelled substitute: near-solution initialization at n = 3, 5, 7, 9.
- **Near-solution compiling (Fig. 4).** n = 10 and 14, N ∈ {1, 2}.
- **Generalization-gap scaling.** The exponent of the gap against N, fitted
  across all QCNN sweeps (an extension, E7).

Updates and deviations:

- **Optimizer (QCNN).** Adam (lr 0.01, selected on a validation split)
  replaces SPSA, whose gains are not reported. An SPSA control run gives the
  same test accuracy within seed variance.
- **QCNN architecture.** The gate parameterization is not in the paper; it
  is inferred from the follow-up code of Gil-Fuster et al.
- **QCNN loss.** Only Eq. (12) (mean probability of the label outcome) is
  implemented. The paper trains "while additionally taking the number of
  misclassified points into account" without giving the form or weight of
  that term, so it is **omitted**, not inferred. With this loss alone, a lower
  training loss does not imply fewer misclassified training points (see
  Limitations).
- **Compiler.** The VAns structure search is not released. We use a fixed
  QFT-layout ansatz of general two-qubit gates with qFactor sweeps. The
  optimizer objective is the phase-sensitive state-pair overlap
  `1 − |mean_i ⟨φ_i|V|ψ_i⟩|²` (ambiguity A1 in `LOG.md`); the reported losses
  remain the paper's phase-blind risk. This objective uses the relative
  phases of different target states, which independent preparations of the
  pairs `(ψ_i, φ_i)` do not provide. For computational-basis inputs it equals
  the Hilbert–Schmidt overlap of `U†V` restricted to the training columns, so
  the basis-state experiments compile `U` from phase-consistent columns of its
  matrix rather than learn it from independent state pairs. For Haar and MPS
  inputs, a linearization at the solution gives the same identifiability under
  both objectives.
- **Sizes.** No MPS simulation, so the paper's n = 20–40 (Fig. 4) and n = 32
  (Fig. 2c) are not run.
- **Seeds.** 3 seeds at n = 16, 5 at n = 8 and 8 for compiling. The paper
  shows single runs.
- **Data.** Training and test data are regenerated from the paper's
  Hamiltonian (same distribution, different instances). Training points stay
  at least 0.5 from every phase boundary; the paper does not give this
  margin. Test points are uniform with no margin, so training and test
  distributions differ: the reported train–test gap therefore contains a
  distribution-shift term, separated out under "Generalization gap under the
  training distribution".
- **Not reproduced.**
  - Fig. 3b/c (C9, C10): the substitute ansatz does not train at n = 9 from
    random gates.
  - The Theorem 3 K-analysis (C3): per-gate changes are recorded in
    `metrics.json` (`gate_changes_diamond`) but not analysed.
  - The VAns experiments (C4).
- **Added.** A partial photonic (MerLin) adaptation and a classical baseline
  with a similar trainable-parameter count on physics-chosen features; both are independent of the paper and labelled as such (sections
  below).

## Project Layout

```text
papers/QML_generalization_few_data/
|-- README.md, LOG.md, FEEDBACK.md, INSIGHTS.md, CONFLUENCE.md, VISITED_URLS.md
|-- requirements.txt, cli.json, notebook.ipynb
|-- configs/      defaults, smoke, *_original (paper), *_merlin / pcompile_* (Phase 4), observables_classical* (Phase 5)
|-- lib/
|   |-- runner.py               train_and_evaluate entry point (experiments: qcnn_phase, compile, photonic_compile, observable_baseline)
|   |-- hamiltonian.py, data.py generalized cluster ground states, phase labels, compiling states
|   |-- qcnn.py, training.py    qubit QCNN, Eq. 12 loss, Adam / SPSA, checkpoints
|   |-- compiling.py            fixed-layout QFT ansatz, qFactor sweeps
|   |-- qcnn_merlin.py, compiling_merlin.py   MerLin adaptation (Phase 4)
|   |-- observables_classical.py              classical baseline (Phase 5)
|   |-- statevector.py          batched pure-state simulation helpers
|   |-- paper_values.py         values read from the paper's figures
|   `-- experiment_logging.py, summary.py, plotting.py
|-- utils/        sweep.py (coordinator), verify_sweep.py, compare_baselines.py, fit_gap_exponent.py,
|                 gap_decomposition.py, compile_success_table.py, build_ground_state_cache.py, export_run_table.py, plot_*.py
|-- tests/        81 tests (pytest)
|-- results/      curated figures and JSON tables used in this README; run_table.csv (one row per completed run)
`-- outdir/       raw runs and sweeps (disposable, git-ignored)
```

## Install and How to Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r papers/QML_generalization_few_data/requirements.txt
```

Smoke runs (infrastructure checks, not results; under a minute each):

```bash
# From the repo root
python implementation.py --paper QML_generalization_few_data --config configs/smoke.json
python implementation.py --paper QML_generalization_few_data --config configs/smoke_compile.json

# From inside papers/QML_generalization_few_data
python ../../implementation.py --config configs/smoke.json
```

Paper experiments (one run = one training; grids over `N`, `n` and seeds are
separate runs):

```bash
# E1s: minimal QCNN phase recognition at n = 8 (repeat for N in {5, 10, 30}, seeds 0-4)
python implementation.py --paper QML_generalization_few_data --config configs/qcnn_e1s_original.json --n-train 10 --seed 0

# Fig. 2a / 2b: n = 16 (10000 test points generated in chunks; slow on a loaded machine)
python implementation.py --paper QML_generalization_few_data --config configs/qcnn_fig2a_original.json
python implementation.py --paper QML_generalization_few_data --config configs/qcnn_fig2b_original.json --n-train 25

# Fig. 3a: QFT compiling, N_min vs n (repeat over n, N, both distributions, seeds 0-7)
python implementation.py --paper QML_generalization_few_data --config configs/compile_fig3a_original.json --n-qubits 5 --n-train 8 --train-distribution haar --seed 0

# Fig. 4: near-solution compiling, N in {1, 2}
python implementation.py --paper QML_generalization_few_data --config configs/compile_fig4_original.json --n-qubits 10 --n-train 2
```

Photonic adaptation (MerLin, Phase 4):

```bash
# Photonic QCNN, dense interferometer (n in {6, 8, 10}) and conv+pool network (n = 6; n = 8 with 2 levels)
python implementation.py --paper QML_generalization_few_data --config configs/qcnn_e1s_merlin_dense.json --n-qubits 6 --n-train 10 --learning-rate 0.03
python implementation.py --paper QML_generalization_few_data --config configs/qcnn_e1s_merlin_qcnn.json --n-train 10 --learning-rate 0.1
python implementation.py --paper QML_generalization_few_data --config configs/qcnn_e1s_merlin_qcnn.json --n-qubits 8 --conv-pool-stages 2 --n-train 30 --learning-rate 0.1

# Two-photon interferometer learning (Fig. 3a / Fig. 4 analogs) and the random-initialization control
python implementation.py --paper QML_generalization_few_data --config configs/pcompile_near.json --n-modes 8 --n-train 2 --train-distribution haar
python implementation.py --paper QML_generalization_few_data --config configs/pcompile_random.json --n-modes 4 --n-train 10 --train-distribution fock_basis
```

Classical baseline (Phase 5; similar parameter count, physics-chosen features):

```bash
# MLP (default) and logistic regression on local observables, same data as the QCNN at equal seed
python implementation.py --paper QML_generalization_few_data --config configs/observables_classical.json --n-qubits 8 --n-train 10 --l2 0.01 --seed 0
python implementation.py --paper QML_generalization_few_data --config configs/observables_classical.json --classifier logistic --learning-rate 0.05 --l2 0.01
python implementation.py --paper QML_generalization_few_data --config configs/observables_classical.json --feature-estimation shots
python implementation.py --paper QML_generalization_few_data --config configs/observables_classical_n16.json --l2 0.01

# Comparison table and figure from completed sweeps (exact commands in LOG.md)
cd papers/QML_generalization_few_data
python utils/compare_baselines.py --name phase5_comparison --system "qubit QCNN" <sweep dirs> - --system "classical MLP" <sweep dirs> classifier=mlp --reference "qubit QCNN"
python utils/plot_baseline_comparison.py results/phase5_comparison.json --name phase5_comparison --scope "<scope>" --title "<title>"
```

The n = 16 configs read cached ground states. Build the caches once (about
20 min with 4 workers, 5.2 GB, written to `data/QML_generalization_few_data/ground_states/`):

```bash
cd papers/QML_generalization_few_data
python utils/build_ground_state_cache.py --config configs/qcnn_fig2a_original.json --split test --workers 4
python utils/build_ground_state_cache.py --config configs/qcnn_fig2a_original.json --split validation --workers 4
```

Multi-seed sweeps go through the coordinator, which writes
`outdir/sweeps/<name>_<timestamp>/` with `sweep.log`, `sweep_status.json` and
`summary.json`. For example, the E1s sweep:

```bash
# From the repo root
python papers/QML_generalization_few_data/utils/sweep.py --name e1s --seeds 0 1 2 3 4 --max-parallel 3 \
  --variant N5 configs/qcnn_e1s_original.json "--n-train 5 --learning-rate 0.01" \
  --variant N10 configs/qcnn_e1s_original.json "--n-train 10 --learning-rate 0.01" \
  --variant N30 configs/qcnn_e1s_original.json "--n-train 30 --learning-rate 0.01"
```

The exact command of every sweep is in `LOG.md` and in each sweep's
`sweep_status.json`. Tables and figures are regenerated from the sweep
directories by `utils/verify_sweep.py`, `utils/compile_success_table.py`,
`utils/fit_gap_exponent.py`, `utils/compare_baselines.py` and the
`utils/plot_*.py` scripts; each docstring shows its usage.

The in-distribution gap decomposition re-scores the stored QCNN runs (no
training; about 45 minutes for the n = 16 sweeps) and then summarizes them:

```bash
cd papers/QML_generalization_few_data
python utils/gap_decomposition.py score outdir/sweeps/<sweep> --output outdir/analysis/gap_decomposition/<sweep>.npz
python utils/gap_decomposition.py summarize outdir/analysis/gap_decomposition/*.npz --output results/gap_decomposition.json
```

The walkthrough notebook (`notebook.ipynb`) reads `results/run_table.csv` and re-runs a
representative subset live through the shared runtime (about 3 minutes on one CPU thread).
Refresh the table after new sweeps, then run the notebook from the paper folder:

```bash
cd papers/QML_generalization_few_data
python utils/export_run_table.py outdir/sweeps --output results/run_table.csv
python -c "import nbformat, nbclient; nb = nbformat.read('notebook.ipynb', 4); nbclient.NotebookClient(nb, timeout=900).execute(); nbformat.write(nb, 'notebook.ipynb')"   # or Run All in Jupyter
```

Each run writes `outdir/run_YYYYMMDD-HHMMSS/` with `config_snapshot.json`,
`run.log`, `run_status.json`, `metrics.json` and `checkpoints.pt` (QCNN),
`final_gates.pt` (compiler) or `model.pt` (classical baseline).

## Configuration

- `configs/defaults.json`: lightweight default (QCNN, n = 8, short Adam run).
- `configs/smoke.json`, `configs/smoke_compile.json`: smoke runs.
- `configs/qcnn_e1s_original.json`: minimal experiment E1s (n = 8).
- `configs/qcnn_fig2a_original.json`, `qcnn_fig2b_original.json`,
  `qcnn_fig2b_reduced.json` (2000 test points), `qcnn_fig2c_original.json`:
  paper Fig. 2.
- `configs/qcnn_fig2c_n16.json`: Fig. 2c at n = 16 (cached test states).
- The named qubit QCNN configs keep the pre-selection learning rate 0.03.
  Every reported qubit QCNN run passed `--learning-rate 0.01` (the S0
  selection; recorded as `candidate` in each `config_snapshot.json`), so
  reproduce them with that flag.
- `configs/qcnn_e1s_spsa_control.json`: SPSA optimizer control;
  `configs/qcnn_e1s_unshared_control.json`: one block per position (larger T).
- `configs/compile_fig3a_original.json`, `compile_fig3bc_original.json`:
  paper Fig. 3; `configs/compile_fig4_original.json`: paper Fig. 4.
- `configs/compile_fig3a_near_solution.json`: substitute Fig. 3a protocol
  (gates start at spectral distance 0.1 from the QFT gates);
  `compile_fig3a_phase_blind.json`, `compile_fig3a_near_phase_blind.json`:
  controls that optimize the phase-blind risk instead (ambiguity A1).
- `configs/qcnn_e1s_merlin_dense.json`, `configs/qcnn_e1s_merlin_qcnn.json`:
  photonic QCNN (MerLin, `model.backend = "merlin"`, `model.conv_pool_stages`
  0 or ≥ 1).
- `configs/pcompile_near.json`, `configs/pcompile_random.json`: two-photon
  interferometer learning (`experiment.name = "photonic_compile"`),
  near-teacher and random initialization.
- `configs/observables_classical.json`, `configs/observables_classical_n16.json`:
  Phase 5 classical baseline (`experiment.name = "observable_baseline"`;
  `model.classifier` `mlp` or `logistic`, `model.hidden`, `model.l2`;
  `evaluation.feature_estimation` `exact` or `shots`).
- `cli.json`: authoritative paper-specific CLI schema (`--experiment`,
  `--n-qubits`, `--n-train`, `--n-test`, `--train-distribution`,
  `--optimizer`, `--iterations`, `--learning-rate`, `--num-threads`,
  `--boundary-margin`, `--conv-pool-stages`, `--n-modes`, `--classifier`,
  `--hidden`, `--l2`, `--feature-estimation`, and the sweep bookkeeping flags
  `--sweep-id`, `--candidate`, `--repetition`). Global flags (`--config`,
  `--outdir`, `--seed`, `--dtype`, `--device`, `--log-level`, `--data-root`)
  come from the shared runtime.

## Data

The paper publishes no dataset (its data availability statement is commented
out in the arXiv source). All of its data are synthetic, and this reproduction
regenerates them on the fly from the paper's explicit model:

- ground states of the generalized cluster Hamiltonian (Eq. 11), periodic
  chain, exact sparse diagonalization for n <= 16, with 4 phase labels from
  the analytic boundaries; training points uniform in (J1, J2) at distance
  ≥ 0.5 from every boundary, drawn from the run seed; validation 200 points
  (seed 1001), test 1000 points (seed 2002; n = 16: 10000 points);
- random computational-basis, Haar-random and random-MPS input states, and the
  n-qubit QFT target for the compiling experiments.

The generator specification (shapes, label map, sampling, seeds, tests) is in
`LOG.md` under "Phase 2 synthetic data specification". Results use the same
data-generating process as the paper but different random instances. The
authors' exact training points are not available. The n = 16 validation and
test ground states are cached under
`data/QML_generalization_few_data/ground_states/` (provenance in
`*_build.json`).

Reference asset (not the paper's data): the Zenodo release of Gil-Fuster et
al., arXiv:2306.13461 (DOI 10.5281/zenodo.10277124, v1.0.0, CC-BY 4.0). It is
used only to cross-check the phase labels against their 1000-point labelled
test sets. Local path (git-ignored):
`data/QML_generalization_few_data/gilfuster2023_zenodo_10277124/`.

```bash
D=data/QML_generalization_few_data/gilfuster2023_zenodo_10277124
mkdir -p $D/archive $D/extracted
curl -sSL -o $D/archive/understanding_QML_rethinking_gen-v1.0.0.zip \
  "https://zenodo.org/api/records/10277124/files/bpcarlos/understanding_QML_rethinking_gen-v1.0.0.zip/content"
md5 $D/archive/understanding_QML_rethinking_gen-v1.0.0.zip   # 4dc5613b0f4a0ca61009524da32a409a
unzip -q -o $D/archive/understanding_QML_rethinking_gen-v1.0.0.zip -d $D/extracted
```

Its n = 8/16/32 `.npy` files under `real_labels/` and `random_labels/` are
pickled object arrays. They are not loaded, because unpickling untrusted files
can execute code.

## Results Obtained and Comparison with the Paper

Scope labels:

- `preliminary`: n = 8 trend runs.
- `partial`: paper protocol with fewer seeds, test points or sizes.
- `substitute`: changed protocol.
- `paper-accurate`: the paper's test set and sizes.

All numbers are read from `metrics.json` and are means ± sample std over
seeds; sweep paths and verification commands are in `LOG.md`
("Sweep results", "Statistical summary"). Paper values read from figures are
marked ≈. Delta = reproduced − paper where both are numbers.

| Paper item | Claim tested | Paper value | Reproduced value | Delta | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| Fig. 2a | C5 QCNN classifies the 4 phases (n = 16, N = 30) | "almost all" of 10000 test points correct | test acc. 0.830 ± 0.129 (0.9145, 0.6824, 0.8945); train acc. 1.000 / 0.767 / 1.000 | N/A (no paper number) | partial: two seeds miss 9–11 % | yes: errors on boundaries (seeds 0, 2) | partially reproduced | 3 | `paper-accurate` test set, Adam; no training set contained a trivial-phase point (trivial-row test acc. 0.00–0.02); seed 1 has the lowest training loss (0.011) but train acc. 0.767, still descending at iteration 500 (see Limitations) |
| Fig. 2b | C6 test tracks train more closely as N grows (n = 16) | N = 25: test ≈ 0.94 at train 1.0 | N = 25 test 0.770 ± 0.148 (best 0.882); slope test vs train 0.59 (N = 5) → 0.78 / 0.75 / 0.80 (N = 8 / 10 / 25) | ≈ −0.17 (N = 25) | no | yes (slope rises from N = 5) | direction reproduced | 3 | `partial`: 2000 test points; N = 8 / 10 / 25 not separable |
| Fig. 2c | C7 same behaviour across n | curves for n = 8, 16, 32 overlap; N = 5 test ≈ 0.6 | loss gap at N = 19: 0.033 for n = 8, 12, 16 (in-distribution 0.014 / 0.010 / 0.009); N = 14: 0.045 / 0.040 / 0.042; N = 5 test 0.71–0.78 | N = 5 test ≈ +0.11 to +0.18 (within seed std 0.17–0.20) | no consistent trend with n; equality not established (paired n = 8 − 16 in-distribution difference at N = 19: +0.005, bootstrap [−0.005, 0.014], 3 seeds; 2 of 10 paired n-contrasts exclude 0, with opposite signs) | yes (slopes rise with N at every n) | consistent, weak test | 3 | `partial`: n = 12 replaces n = 32; training couplings shared across n |
| Thm. 1 | C1 gap ∈ O(√(T log T / N)) | upper bound | reported loss gap falls with N in every sweep (per-run fits in `results/gap_exponent*.json`: b from −0.40 to −0.84, 3 of 6 bootstrap intervals include 0; cell-mean fits in `results/gap_decomposition.json`: −0.50 to −0.83); the reported gap contains a boundary-shift term of +0.011 to +0.033 that does not shrink with N; in-distribution gap at the largest N 0.004–0.014 | N/A (bound) | not a test of the rate: exponents from 2–4 nested N values are descriptive, and an upper bound with unknown constants is not tested by a fitted slope | yes (gap falls with N in every sweep) | trend supported; rate not tested | 3–5 | `preliminary` / `partial`; see "Generalization gap under the training distribution" |
| Thm. 1–2 | C1, C2 gap vs T | gap grows at most like √T | unshared T = 19 vs shared T = 5 at n = 8: reported gap ratio 1.05 / 1.18 / 1.00 (N = 5 / 10 / 30), within one std at every N | N/A (bound) | not a test (an upper bound is not tested by a smaller observed ratio) | T growth not observed | not contradicted | 5 | capacity control S2; the unshared model fits training data 3–10× more tightly |
| Fig. 3a | C8 computational-basis N_min grows with n | (N_min 1/8, 7/8) n = 3: 6, 7; n = 9: 18, 27 | random init n = 3: 6 (1/8 runs succeed at N = 6), 7 (8/8 at N = 7; 0/8 for N ≤ 5); near-solution n = 3: 0/8 at N = 4, 8/8 at N = 8 (bracket (4, 8], consistent); near-solution n = 5, 7, 9: paper value inside our factor-2 grid bracket (n = 9: (16, 32]) | 0, 0 (n = 3) | equal at n = 3, conditional on the phase-sensitive objective; bracketed n = 5–9 | yes | reproduced at n = 3 under the A1 objective; bracketed | 8 | the phase-blind risk cannot identify the QFT from basis states (exact symmetry `V → V·exp(iθZ₀)`); n ≥ 5 `substitute` (near-solution init) |
| Fig. 3a | C12 Haar inputs need a constant number of states | 3, 4 at every n | random init n = 3: 4 (3/8), 5 (8/8); near-solution (7/8 level): 4, 3, 1, 1 at n = 3, 5, 7, 9 | +1, +1 (n = 3) | 1/8 level: structural to this ansatz (N = 3 admits exact families of distinct circuits that fit the training states); 7/8 level: threshold effect (N = 4: 8/8 runs have test infidelity < 1e−5, 3/8 pass ‖U−V‖_F² < 1e−5) | yes: Haar ≤ basis at every n | qualitative | 8 | fixed ansatz, not VAns; near-solution prior lowers Haar N_min below the paper |
| Fig. 3b/c | C9, C10 success vs N at n = 9 | success rises with N | not run | — | — | — | not reproduced | — | the substitute does not train from random gates at n ≥ 4 |
| Fig. 4 | C11 N = 2 suffices, N = 1 does not | N = 2: test ≈ 1e−6 at train ≈ 1e−10; N = 1: test ≈ O(1) | N = 2: test infidelity 1.7e−10 to 1.8e−8 (n = 10), 4.4e−10 to 8.6e−9 (n = 14); N = 1: train risk ≤ 2e−7, test 0.50–0.86 | N = 2 ≥ 2 orders of magnitude lower | order of magnitude or better | yes: "20 / 20" counts all 20 runs (n = 10, 14 × N = 1, 2 × 5 seeds): every N = 1 run has test infidelity ≥ 0.50 and every N = 2 run ≤ 1.8e−8. The paper's Fig. 4 reports test error only; its unitary threshold (‖U−V‖_F² < 1e−5, Fig. 3) is a different criterion, computed here only at n = 10, where 3/5 N = 2 runs pass (the other two: 1.4e−5, 2.2e−5, stopped at the training tolerance) | reproduced | 5 | `partial`: n = 10, 14 of 10–40; χ = 2 MPS states, near-solution init; infidelity = paper's squared trace distance / 4; Frobenius not computed at n = 14 |
| Thm. 3 | C3 gap ∈ O(√(K / N)) | bound | not analysed | — | — | — | not tested | — | per-gate changes recorded in `metrics.json` |
| VAns | C4 | — | not run | — | — | — | not planned | — | VAns code unreleased for this paper |

Controls (Phase 3):

- **Optimizer.** SPSA reaches test acc. 0.725 ± 0.034, against 0.737 ± 0.155
  with Adam (n = 8, N = 10, 5 seeds).
- **Compiler objective.** Optimizing the paper's literal phase-blind risk
  gives 0/48 successes (n = 3: N = 4, 8; n = 5: N = 4, 8, 16, 32; 8 seeds
  each), even with a complete basis (N = 8 at n = 3, N = 32 at n = 5). The
  phase-sensitive objective on the same settings gives 24/48: 8/8 at n = 3,
  N = 8 and at n = 5, N = 16 and 32, and 0/8 at every smaller N. The reason is exact: for
  computational-basis inputs the phase-blind risk is unchanged by
  `V → V·exp(iθZ₀)` (absorbed into the first gate), which moves the circuit
  away from the QFT (‖U−V‖_F² = 3.76 at θ = 0.7). The computational-basis
  N_min values therefore depend on the phase-sensitive objective, which uses
  phase information that independent state pairs do not provide.
- **Boundary margin.** Lowering the margin to 0 or 0.25 adds both
  trivial-phase points and hard near-boundary points to the training set, so
  this control does not isolate the effect of trivial-phase coverage. Overall
  test accuracy at N = 30: 0.887 (margin 0.5) vs 0.84 (margins 0 and 0.25).
  With margin 0 the training and test distributions coincide and the loss gap
  is 0.0334 (N = 10) and 0.0143 (N = 30).

### Generalization gap under the training distribution

Theorem 1 bounds the gap between the population risk and the training risk
for training data drawn from the same distribution as the test data. Here the
training points are uniform in the parameter box with points closer than 0.5
to a phase boundary rejected (`lib/hamiltonian.py::sample_couplings`, no
class conditioning), while test points are uniform with no margin. The test
points at distance ≥ 0.5 are therefore an i.i.d. sample of the training
distribution, and on the sample the reported gap splits exactly as

`G = (R_far − R_train) + (1 − π)(R_near − R_far)`,

the in-distribution gap plus a boundary-shift term (π = retained fraction).

- **Distributions.** Training couplings: uniform on the parameter box,
  points with boundary distance < 0.5 rejected (margin 0 or 0.25 in the
  margin control). Test couplings: uniform, no margin, one fixed sample per
  (n, sweep) shared by every run. Retained test points (distance ≥ 0.5):
  667 / 1000 (n = 6, 8, 10), 1333 / 2000 (Fig. 2b, 2c), 6681 / 10000
  (Fig. 2a).
- **Runs.** `utils/gap_decomposition.py score` recomputes the per-point test
  losses of all 124 qubit QCNN runs behind reported results (8 sweeps; the
  9 learning-rate selection runs of `qcnn_lr` are not scored). Every
  recomputed mean equals the stored `final.test_loss` to ≤ 1.2e−16.
  `summarize` writes
  [results/gap_decomposition.json](results/gap_decomposition.json).
- **Uncertainty.** Percentile intervals from a two-way bootstrap (2000
  draws, generator seed 0). Each draw resamples seeds once for the whole
  sweep, because one seed fixes both the training draw (nested across N,
  shared across n) and the initialization, and resamples test points once
  for all runs, because they share one test sample. Every cell of a sweep is
  evaluated on the same draw, so differences between cells of one sweep
  (`contrasts`, across n at equal N) are paired. Contrasts between different
  sweeps are not computed.
- **What the intervals do not cover.** Test-point resampling only captures
  test-sample noise; it does not substitute for independent training seeds.
  With 3–5 seeds the seed resampling has few distinct outcomes, so the
  intervals are optimistic, and a t-interval over seeds is wider (for
  example ± 0.025 instead of [−0.005, 0.014] for the n = 8 − 16 contrast).

| Sweep | n | N | Reported gap | In-distribution gap [95 %] | Shift term |
|---|---:|---:|---:|---:|---:|
| e1s (5 seeds) | 8 | 5 / 10 / 30 | 0.0745 / 0.0481 / 0.0301 | 0.0538 [0.022, 0.093] / 0.0258 [0.011, 0.042] / 0.0074 [0.004, 0.011] | 0.021 / 0.022 / 0.023 |
| qubit_n6_n10 (5 seeds) | 6 | 5 / 10 / 30 | 0.1004 / 0.0730 / 0.0334 | 0.0770 / 0.0436 / 0.0103 [0.005, 0.016] | 0.023 / 0.030 / 0.023 |
| qubit_n6_n10 (5 seeds) | 10 | 5 / 10 / 30 | 0.0838 / 0.0826 / 0.0229 | 0.0587 / 0.0565 / 0.0038 [−0.0003, 0.008] | 0.025 / 0.026 / 0.019 |
| fig2c (3 seeds) | 8 / 12 / 16 | 19 | 0.0330 / 0.0335 / 0.0328 | 0.0140 / 0.0103 / 0.0087 | 0.019 / 0.023 / 0.024 |
| fig2b (3 seeds) | 16 | 5 / 25 | 0.0928 / 0.0350 | 0.0631 / 0.0058 [0.0010, 0.0101] | 0.030 / 0.029 |
| fig2a (3 seeds) | 16 | 30 | 0.0335 | 0.0067 [0.0034, 0.0103] | 0.027 |
| e1s_margin, margin 0 | 8 | 10 / 30 | 0.0334 / 0.0143 | same (no shift) | 0 |

Reading:

- The shift term is between +0.011 and +0.033 in every cell with a margin,
  and it does not shrink with N. At the largest N it is most of the reported
  gap.
- One of 124 runs has a negative in-distribution gap (n = 10, N = 30).
- Exponents fitted on cell means of the margin-0.5 sweeps change from −0.50
  to −0.83 (reported) to −0.97 to −2.27 (in-distribution; the Fig. 2c n = 16
  value uses two N values, and 0.7 % (Fig. 2b) and 3.5 % (n = 10) of
  bootstrap draws are undefined because a cell mean is ≤ 0). Both
  sets are descriptive. Theorem 1 is an upper bound with unknown constants:
  a gap curve that stays below it is consistent with it whatever its slope,
  so neither set of exponents tests the bound's rate.
- Across n (Fig. 2c, `contrasts` in the JSON; same seeds, training
  couplings and test points): at N = 19 the n = 8 − n = 16 in-distribution
  difference is +0.005 (bootstrap [−0.005, 0.014]; a t-interval over the 3
  seeds gives ± 0.025). Of the 10 in-distribution contrasts between n values
  at equal N, 2 exclude 0, with opposite signs: n = 8 − 12 at N = 5 (−0.020)
  and n = 12 − 16 at N = 19 (+0.002). There is no consistent trend with n,
  but equality is not established.
- Rescoring check: the utility rebuilds each test split through the runs'
  own loader and checkpoint, and its mean test loss equals the stored
  `final.test_loss` to ≤ 1.2e−16 in every scored run (tolerance 1e−3, see
  the coverage table in `LOG.md`). An earlier stand-alone recomputation of
  the n = 12 states, outside the loader, differed by up to 5e−4; this is
  attributed to the eigensolver returning a different vector of a
  near-degenerate ground space and was not investigated further.

### Sweeps

Every sweep below is a `COMPLETE SWEEP`: observed coverage equals the plan,
every included run is `COMPLETED` with a validated `run.log` /
`run_status.json` and a finite `metrics.json` (`utils/verify_sweep.py` with
the logging validator). Common protocol: final checkpoint (no checkpoint
selection), metrics from `metrics.json` `final`, mean ± sample std over seeds.
Full per-candidate tables are in `LOG.md` ("Sweep results", "Phase 4
execution notes", "Phase 5 execution notes") and in the curated
`results/*.json`.

| Sweep | Purpose | Runs (completed / expected) | Metric, split | Selection |
|---|---|---:|---|---|
| S0 `qcnn_lr` | QCNN learning rate | 9 / 9 | validation loss (Eq. 12), minimize | lr 0.01 (tie with 0.03 within 0.005 → smallest) |
| S1 `e1s` | E1s, n = 8 | 15 / 15 | test acc., loss gap | none |
| S2 `e1s_unshared` | capacity control | 15 / 15 | same | none |
| S3 `e1s_spsa` | optimizer control | 5 / 5 | same | none |
| S4 `fig2b` | Fig. 2b | 12 / 12 | same, 2000 test points | none |
| S5 `fig2a` | Fig. 2a | 3 / 3 | same, 10000 test points | none |
| S6 `fig2c` | Fig. 2c | 24 / 24 | same | none |
| S7 `fig3a_random` | Fig. 3a, random init | 152 / 152 | success count / 8 (`‖U−V‖_F² < 1e−5`) | none |
| S8 `fig3a_near` | Fig. 3a, substitute | 304 / 304 | same | none |
| S8b `fig3a_near_phase_blind` | objective control (A1) | 48 / 48 | same | none |
| S9 `fig4` | Fig. 4 | 20 / 20 | final test / train infidelity | none |
| S10 `e1s_margin` | boundary-margin control | 20 / 20 | test acc., per-class acc. | none |
| P0a `merlin_lr_dense` | photonic dense lr | 9 / 9 | validation loss, minimize | lr 0.03 (tie with 0.1 → smallest) |
| P0b `merlin_lr_qcnn` | photonic conv+pool lr | 9 / 9 | validation loss, minimize | lr 0.1 (no tie) |
| P1 `merlin_dense` | photonic dense, n = 6, 8, 10 | 45 / 45 | test acc., loss gap | none |
| P2a `merlin_qcnn_n6` | photonic conv+pool, n = 6 | 15 / 15 | same | none |
| P2b `merlin_qcnn_n8` | photonic conv+pool, n = 8 | 3 / 3 (attempt 2; attempt 1 coordinator FAILED, excluded) | same | none |
| P3 `qubit_n6_n10` | qubit QCNN control, n = 6, 10 | 30 / 30 | same | none |
| C1 `pcompile_near` | interferometer learning, Fig. 3a analog | 328 / 328 | success count / 8 | none |
| C2 `pcompile_random` | random-init control | 16 / 16 | success count / 8 | none |
| C3 `pcompile_fig4` | Fig. 4 analog | 20 / 20 | test loss, train objective | none |
| T0 `classical_tune` | baseline regularization | 24 / 24 | validation acc., maximize | λ = 0.01 for both models (tie with 1e−3 within 0.01 → largest λ) |
| B1–B4 `classical_*` | classical baseline | 45 + 45 + 30 + 6 / 126 | test acc., acc. gap | none |

Selection sweeps (full candidate tables; differences between tied or
leading candidates are smaller than the seed std, so a selection fixes a
value without claiming superiority; the test split is never used):

| Sweep | Candidate | Runs | Mean validation metric ± std |
|---|---|---:|---|
| S0 (loss) | lr 0.01 / 0.03 / 0.1 | 3 each | 0.0590 ± 0.0412 / 0.0618 ± 0.0459 / 0.0808 ± 0.0331 |
| P0a (loss) | lr 0.01 / 0.03 / 0.1 | 3 each | 0.0846 ± 0.018 / 0.0749 ± 0.015 / 0.0738 ± 0.014 |
| P0b (loss) | lr 0.01 / 0.03 / 0.1 | 3 each | 0.1502 ± 0.007 / 0.1321 ± 0.022 / 0.1248 ± 0.013 |
| T0 logistic (acc.) | λ 1e−3 / 1e−2 / 1e−1 / 1 / 10 | 3 each | 0.890 / 0.887 / 0.765 / 0.405 / 0.405 |
| T0 MLP (acc.) | λ 0 / 1e−3 / 1e−2 | 3 each | 0.873 / 0.887 / 0.890 |

Figures (in `results/`, regenerated by `utils/plot_*.py`):

- [Fig. 2a phase map](results/fig2a_phase_map.png)
- [Fig. 2b](results/fig2b_test_vs_train.png)
- Fig. 2c: [N = 5](results/fig2c_N5_test_vs_train.png),
  [N = 14](results/fig2c_N14_test_vs_train.png),
  [N = 19](results/fig2c_N19_test_vs_train.png)
- [gap vs N](results/e1s_gap_vs_ntrain.png)
- Fig. 3a: [random init](results/fig3a_random_init.png),
  [near-solution](results/fig3a_near_solution.png)
- [Fig. 4](results/fig4.png)

The gap-exponent fits are in `results/gap_exponent*.json`.

## Fair Baselines

The paper reports no baseline and claims no advantage; its claim is
generalization from few data. The control asks whether that is specific to
the quantum model (baseline state `MISSING_OR_UNFAIR`; an independent
control, not part of the paper).

- **Models.** Logistic regression (28 parameters, simplest reference, not
  parameter-matched) and a tanh MLP 6 → h → 4 (81 parameters at h = 7 for
  n ≤ 8, 103 at h = 9 for n ≥ 10; within 10 % of the QCNN's 75 / 105
  angles).
- **Features.** Six site-averaged few-body expectation values of each ground
  state: the three Hamiltonian terms ⟨Z⟩, ⟨XX⟩, ⟨XZX⟩, half-chain ⟨XX⟩, an
  SPT string and a Z string. Chosen from the model's physics before any
  classical run. A control estimates every expectation from 8192 shots.
- **Protocol.** Same training points (same seed → same (J1, J2) draw), same
  validation and test sets as the QCNN; full-batch Adam, 1000 iterations,
  cross-entropy + λ‖W‖², final iterate; λ = 0.01 selected on validation
  (T0). Paired by seed, 95 % t-interval, tie tolerance 0.02. Frozen in
  `LOG.md` ("Phase 5 Comparison Plan") before any run.
- **Fairness by dimension.**
  - Matched: parameter count (MLP only), training data, evaluation protocol.
  - Not matched: inputs (six exact, physics-chosen local expectation values
    vs exact outcome probabilities of the QCNN; both models are scored on
    exact quantities, and the shot control below matches the per-state
    budget), optimization steps (1000 vs 500), compute and wall time
    (different machine loads).
  - Comparable: tuning budget.
  - The notebook (§8) has the full table.

Full tables: [results/phase5_comparison.md](results/phase5_comparison.md),
[results/phase5_comparison_controls.md](results/phase5_comparison_controls.md).

| n | N | qubit QCNN (75/105 angles) | classical MLP (81/103 params) | classical logistic (28) | QCNN − MLP [95 % CI] | verdict |
|---|---|---|---|---|---|---|
| 6 | 5 | 0.721 ± 0.131 | 0.788 ± 0.154 | 0.789 ± 0.156 | −0.067 [−0.123, −0.011] | classical higher |
| 6 | 10 | 0.764 ± 0.101 | 0.857 ± 0.080 | 0.854 ± 0.075 | −0.093 [−0.256, +0.069] | no separation |
| 6 | 30 | 0.810 ± 0.180 | 0.929 ± 0.013 | 0.926 ± 0.004 | −0.119 [−0.335, +0.097] | no separation |
| 8 | 5 | 0.756 ± 0.160 | 0.796 ± 0.159 | 0.793 ± 0.157 | −0.039 [−0.090, +0.011] | no separation |
| 8 | 10 | 0.737 ± 0.155 | 0.865 ± 0.082 | 0.857 ± 0.075 | −0.128 [−0.345, +0.088] | no separation |
| 8 | 30 | 0.887 ± 0.028 | 0.931 ± 0.006 | 0.921 ± 0.007 | −0.045 [−0.073, −0.016] | classical higher |
| 10 | 5 | 0.725 ± 0.166 | 0.811 ± 0.166 | 0.810 ± 0.165 | −0.086 [−0.248, +0.076] | no separation |
| 10 | 10 | 0.774 ± 0.095 | 0.873 ± 0.089 | 0.870 ± 0.085 | −0.099 [−0.224, +0.026] | no separation |
| 10 | 30 | 0.840 ± 0.042 | 0.941 ± 0.009 | 0.936 ± 0.005 | −0.100 [−0.149, −0.052] | classical higher |
| 16 | 30 | 0.830 ± 0.129 | 0.930 ± 0.002 | 0.927 ± 0.001 | −0.100 [−0.419, +0.219] | no separation |

Test accuracy, mean ± sample std over seeds 0–4 (0–2 at n = 16, the paper's
10000-point test set); majority class 0.47. The MLP's mean is higher in all
10 cells (beyond the tolerance with an interval excluding 0 in 3) and its
train–test accuracy gap is smaller in all 10. Pooled over seeds, the MLP is
higher in 46 of 47 non-tied pairs; this count is descriptive, because the
cells share training couplings across n and nested training sets across N.
Averaged per seed over its cells, the MLP is higher for all 5 seeds
(+0.05 to +0.16); with 5 seeds an exact sign test cannot go below
p = 0.0625. With 8192-shot features the MLP's accuracy changes by at most
0.001, and with a per-state shot budget matched to the QCNN's it is
0.799 / 0.866 / 0.930 at n = 8. The three Hamiltonian-term features alone
give 0.778 / 0.830 / 0.904 at n = 8 (N = 5 / 10 / 30). Controls: an unshared QCNN (T = 19
instead of 5) is not separated from the shared one; the MerLin models are
not better than the qubit QCNN anywhere.

Verdicts: generalization from few data (C5–C7) **partially supported**:
the QCNN generalizes, and on the same training points an MLP given six
exact, physics-chosen local expectation values had a higher mean test
accuracy in all 10 settings (resolved in 3). Physics-informed features are a
legitimate baseline, but they limit the conclusion: the task is easy given
these near-sufficient statistics. Whether generic classical learners on
measurement data (for example classical shadows or all 1–2-local Paulis)
match the QCNN was not tested. T-dependence (C1–C2): partially supported,
bound loose. Compiling (C8, C11, C12): no classical baseline by design.
No quantum or photonic advantage is claimed. Wall-clock times are listed in
the tables but are not comparable (QCNN and MerLin runs on an
oversubscribed shared machine, classical runs on a lightly loaded one).

Figures: [comparison](results/phase5_comparison.png),
[controls](results/phase5_comparison_controls.png).

## Photonic Assessment and MerLin Extension

Status **`PARTIAL_MERLIN_TRANSLATION`** (an adaptation, not part of the
reproduction; simulation only). Mappings considered and the selection
rationale are in `LOG.md`, "Photonic Translation Assessment".

- **Photonic QCNN.** The n-qubit ground state is loaded as a two-photon state
  (one photon per register of 2^(n/2) modes) into MerLin's `QCNNClassifier`
  (Fock space, photon-number-resolving detection). Its classical readout is
  replaced by a fixed grouping of outcomes into the 4 phases, so every
  trainable parameter is photonic and the paper's loss (Eq. 12) applies
  unchanged. Two variants: a dense universal interferometer (T = 120 / 496 /
  2016 phases at n = 6 / 8 / 10) and a hierarchical conv+pool network (T = 32
  at n = 6, 36 at n = 8). Same data, splits, test sets and seeds as the qubit
  QCNN; 300 Adam iterations, learning rate selected on validation.
- **Interferometer learning (analog of Figs. 3a and 4).** A student MZI mesh
  (m² phases) learns a teacher mesh from two-photon input/output state pairs,
  with Fock-basis or Haar training states, near-teacher initialization
  (ε = 0.1), m ∈ {4, 6, 8, 10} (Fig. 3a analog) and m ∈ {12, 16},
  N ∈ {1, 2} (Fig. 4 analog).
- **Changed.** Qubit locality becomes mode-index bits: convolutions act on
  adjacent modes, not on neighbouring spins. The interferometer target is a
  mesh-realizable teacher, not the QFT.
- **Excluded.** A dual-rail copy of the qubit QCNN (needs postselected
  two-qubit gates and 8 photons at n = 8); a Fourier-interferometer target
  (random-start meshes do not fit it even at m = 4); n > 10 for the photonic
  QCNN (cost); VAns; hardware execution; loss and noise models.

Results (means ± sample std over seeds 0–4; 0–2 at n = 8 for the conv+pool
network; 0–7 for interferometer learning). Comparison criteria were fixed in
the Phase 4 plan in `LOG.md` before the runs.

| Question (paper claim) | Qubit (this reproduction) | Photonic | Criterion | Verdict |
|---|---|---|---|---|
| Gap falls with N (C1) | b = −0.58 [−0.84, −0.32] (n = 6), −0.71 [−0.99, −0.42] (n = 10) | dense: b = −0.39 [−0.61, −0.19], −0.47 [−0.70, −0.25], −0.39 [−0.70, −0.10] (n = 6, 8, 10); conv+pool n = 6: −0.44 [−0.70, −0.21] | interval excludes 0 | falls, but not specific: every learner tested shows it (classical MLP 0–1 gap 0.21 → 0.07); part of the dense fall comes from training accuracy dropping (0.92–0.96 at N = 5 to 0.83–0.85 at N = 30); conv+pool is at majority-class level for N ≤ 10 |
| Gap grows at most like √T (C1) | — | dense, N = 30: gap 0.045 / 0.037 / 0.043 for T = 120 / 496 / 2016 (√T ratio 4.1) | reported only | bound loose; no T growth |
| Gap independent of n (C7) | — | conv+pool, N = 30: 0.0331 ± 0.010 (n = 6) vs 0.0331 ± 0.027 (n = 8, 3 seeds) | within pooled std (0.017) | not established: the conv+pool model is near majority-class accuracy (0.47), so its gaps carry no evidence |
| Accuracy comparable | test acc. n = 6: 0.72 / 0.76 / 0.81; n = 8: 0.76 / 0.74 / 0.89; n = 10: 0.73 / 0.77 / 0.84 (N = 5 / 10 / 30) | dense: 0.65 / 0.67 / 0.70 (n = 6), 0.70 / 0.76 / 0.72 (n = 8), 0.62 / 0.68 / 0.74 (n = 10); conv+pool: 0.48 / 0.45 / 0.59 (n = 6), 0.60 (n = 8, N = 30) | within 0.10 | dense borderline (6 of 9 within); conv+pool fails. Train acc. dense: 0.92 / 0.88 / 0.83 (n = 6), 0.92 / 0.96 / 0.85 (n = 8), 0.96 / 0.88 / 0.84 (n = 10); conv+pool 0.76 / 0.64 / 0.68 (n = 6). Majority class 0.47; single dense seeds fall to 0.47 |
| Basis inputs need more states than Haar (C8, C12) | qubit Fig. 3a above | Fock-basis N_min (7/8) 4 / 4 / 16 / 16 vs Haar 1 / 1 / 2 / 3 at m = 4 / 6 / 8 / 10 | basis > Haar at every m | preserved |
| N = 1 fails, N = 2 suffices (C11) | N = 1 test 0.50–0.86, N = 2 ≤ 2e−8 | m = 12, 16: N = 1 test loss 9e−6 / 1e−5, N = 2 4e−5 / 8e−5 (3000-iteration cap, ≈ 10× better at equal train loss for N = 2) | N = 1 ≫ N = 2 | not preserved |
| Random initialization (control) | compiler from random gates trains only at n = 3 | m = 4: 1/8 successes with N = 10 basis or N = 3 Haar states | documented negative | same failure mode |

Reading: in simulation, the dense two-photon interferometer reaches test
accuracy 0.62–0.76 (majority class 0.47) and its loss gap falls with N, as it
does for every learner tested, including the classical MLP; part of the fall
reflects training accuracy dropping with N. The conv+pool network is at
majority-class level for N ≤ 10 (0.45–0.48) and reaches 0.59–0.60 at N = 30,
so its gap values do not show that the paper's behaviour (C7) is preserved.
Amplitude encoding needs the classical state vector and 2^(n/2+1) modes, so
these models test an interferometer on classical amplitude data, not learning
from quantum data; no classical model on the raw amplitudes was run. For
interferometer learning, Fock-basis inputs need many more states than Haar
inputs, as in Fig. 3a. The Fig. 4 contrast does not transfer: one generic
two-photon state already almost fixes the m² phases of the mesh (about
2D − 2 real constraints for m² parameters), whereas the paper's training
states are weakly entangled MPS.

Figures: [gap at n = 6](results/phase4_gap_n6.png),
[dense gap by n](results/phase4_gap_dense_by_n.png),
[gap at n = 10](results/phase4_gap_n10.png),
[Fig. 3a analog](results/phase4_pcompile_near.png),
[Fig. 4 analog](results/phase4_pcompile_fig4.png). Exponent fits:
`results/gap_exponent_phase4_*.json`.

## Hardware-Aware Settings

All photonic results are exact MerLin 0.4.2 simulations (Perceval 1.3.1, CPU,
one thread per run, complex128); none is hardware-executed. Gradients are
exact (autograd through the analytic simulation). No loss, distinguishability
or detector inefficiency is modelled; postselection is `none` everywhere.
Wall-clock is the median per run on an oversubscribed shared machine
(inflated, not comparable across systems).

| Model (sweeps) | Comp. space | Detector | Photons | Modes | Input state / encoding | Measurement | Trainable phases T | Shots | Seeds | Wall-clock / run |
|---|---|---|---:|---|---|---|---|---|---|---|
| Dense interferometer (P0a, P1) | FOCK | PNR | 2 | 16 / 32 / 64 (n = 6 / 8 / 10) | ground-state amplitudes as a two-photon state, one photon per register | Fock probabilities (136 / 528 / 2080 outcomes) grouped into 4 (`ModGrouping`) | 120 / 496 / 2016 | exact; test acc. also from 8192 samples | 0–4 | 0.6 / 2.8 / 10–13 min |
| Conv+pool QCNN, n = 6 (P0b, P2a) | FOCK | PNR | 2 | 16 | as above | QPool partial measurement, 36 Fock outcomes grouped into 4 | 32 | as above | 0–4 | 4.2–4.5 min |
| Conv+pool QCNN, n = 8 (P2b) | FOCK | PNR | 2 | 32 | as above | as above | 36 | as above | 0–2 | 161–167 min |
| MZI mesh learning (C1, C2, C3) | FOCK | none (exact amplitudes) | 2 | 4–10 (C1, C2); 12, 16 (C3) | Fock-basis or Haar two-photon states | complex amplitudes (simulation-only diagnostic) | m² = 16–256 | none | 0–7 (C1, C2), 0–4 (C3) | 0.1–6.2 min |

Detector choice: FOCK with photon-number-resolving detection instead of the
default UNBUNCHED with threshold detection, because the two-photon amplitude
encoding and `QCNNClassifier` are defined in Fock space (bunched outcomes
carry class information). Loading a many-qubit ground state as a two-photon
amplitude state is assumed, not modelled.

## Validity and Confidence

ALPS validity levels (V1 full-data paper-accurate, V2 reduced-compute
real-data, V3 substitute real data, V4 synthetic-data structural, V5
execution only) separate real from synthetic data. The paper's own data are
synthetic, and this reproduction regenerates them from the same,
fully specified process (phase labels agree 1000/1000 with the Gil-Fuster et
al. reference). The rubric has no level for that case; applied literally,
the qubit experiments are **V4**. The gap is recorded in `FEEDBACK.md`.

| Experiment | Scope | Validity | Confidence | Main reason |
|---|---|---|---|---|
| QCNN gap falls with N (C1, Figs. 2b, 2c, E1s) | `partial` / `preliminary` | V4 | medium for the trend | consistent over 124 runs; rate not tested; reported gaps include a shift term |
| QCNN gap independent of n (C7) | `partial` | V4 | low | 3 seeds; no consistent trend, equality not established |
| Fig. 2a accuracy (C5) | `paper-accurate` test set, 3 seeds | V4 | medium for the number, low for its explanation | coverage and seed 1 unresolved |
| Compiling, basis inputs n = 3 (C8) | `partial`, random init | V4 | medium, conditional on the phase-sensitive objective | exact phase-blind symmetry |
| Compiling, Haar inputs and n = 5–9 (C8, C12) | `substitute` (fixed ansatz, near-solution init) | V4 | low for comparison with the paper | ansatz-specific identifiability; factor-2 brackets |
| Fig. 4 (C11) | `partial` (n = 10, 14) | V4 | medium | 10/10 runs per N; ansatz-specific |
| Classical baseline | extension, independent control | not a reproduction level | medium within its scope | physics-chosen features only |
| MerLin adaptation | extension, simulation only | not a reproduction level | low (conv+pool), medium (dense trend) | near majority class; trend shared by all learners |

## Limitations

- **Trivial phase (training coverage).** None of the three Fig. 2a training
  sets contains a trivial-phase point (about 6 % of uniform test points), and
  trivial-phase test accuracy there is 0.00–0.02. Across all QCNN runs,
  trivial-phase accuracy is usually higher when the training set includes
  such points (11 of 12 cells that contain both kinds of seed), but coverage
  is neither necessary nor sufficient: some runs without trivial points reach
  0.33–0.44, and with margin 0 at N = 30 every seed has trivial points while
  trivial-phase accuracy is 0.00–0.70. Within a cell the seed fixes both the
  training draw and the initial angles, so the effect of coverage is not
  quantified; a controlled comparison is listed in `LOG.md` as an open check.
- **Loss and decision rule (Fig. 2a seed 1).** The loss is the mean
  probability of the label outcome and the prediction is the least probable
  outcome. Zero loss implies no training errors (apart from ties), but above
  zero the loss does not track the number of errors: for label 0,
  probabilities (0.010, 0.000, 0.495, 0.495) give loss 0.010 and an error,
  while (0.24, 0.25, 0.25, 0.26) give loss 0.24 and a correct prediction.
  Fig. 2a seed 1 ends with the lowest training loss of the three seeds (0.011)
  but training accuracy 0.767; seeds 0 and 2 reach 1.000 at losses 0.020 and
  0.017. All three were still descending at iteration 500 (slopes −3e−6 to
  −5e−6 per iteration), so whether seed 1 reflects the objective (the
  paper's unspecified misclassification term is omitted) or the
  optimization budget is unresolved. One N = 25 seed of Fig. 2b also ends
  near training accuracy 0.76. With 3 seeds, test accuracies carry a large
  seed std (up to 0.2).
- **No VAns.** From random gates, the fixed-layout compiler trains only at
  n = 3. The Fig. 3a values at n = 5–9 come from a near-solution substitute
  with factor-2 grid brackets. Its Haar-input N_min (1 at n = 7, 9) reflects
  that prior and this ansatz and is not comparable to the paper's value of 3.
- **Compiling identifiability.** The fixed layout contains the exact QFT, so
  N_min values are properties of this ansatz. At n = 3, one to three Haar
  states admit exact families of distinct circuits that fit the training
  states (constructed numerically to residual ≤ 1.4e−15 at ‖U−V‖_F² ≥ 0.12),
  The existence of these alternative circuits is shown constructively (an
  explicit circuit fits the training states). For four or more Haar states
  the evidence is local and first-order only: the linearized residual has no
  free direction at the QFT, and projections started near the QFT returned
  to it. This does not exclude distant exact solutions, and the QFT is a
  singular point of the parametrization (differential rank 43 at the QFT vs
  46 at random gates, n = 3), so first-order counts there are a guide, not a
  proof. One χ = 2 MPS state likewise admits an explicit alternative circuit
  (n = 7), consistent with the N = 1 runs of Fig. 4, which fit the training
  state to ≤ 2e−7 but have test infidelity 0.50–0.86; for two MPS states the
  first-order analysis finds no free direction.
- **Success metric.** The paper defines accurate compilation as
  ‖U − V(α)‖²_F < 1e−5 (Fig. 3 caption; squared and not normalized by
  d = 2^n; checked in the arXiv v2 source). It does not state how the global
  phase is handled. `frobenius_distance_to_qft` stores the squared,
  global-phase-optimal distance `2d − 2|Tr(U†V)|` with the same threshold. Haar-average test
  infidelity is about F/(d+1), so F < 1e−5 is a test-infidelity threshold of
  about 1e−6 at n = 3 and 1e−8 at n = 10, close to the precision set by the
  1e−11 training-objective tolerance. This explains the 3/8 count at n = 3,
  Haar N = 4 (every run has test infidelity ≤ 5.4e−6; the five failures have
  F = 1.2e−5 to 4.0e−5) and the 3/5 count at n = 10, N = 2 in Fig. 4 (test
  infidelity ≤ 1.8e−8). Success counts in this README use the Frobenius
  criterion unless they are labelled as test infidelity.
- **No MPS simulation.** n ≥ 20 (Fig. 4) and n = 32 (Fig. 2c) are not run.
- **Theory checks only.** The theorems are checked for consistency
  (direction of the gap trend), not as inequalities; fitted exponents are
  descriptive and do not test the bound's rate. The reported gaps include a
  train/test distribution-shift term (see "Generalization gap under the
  training distribution"). The K-dependence of
  Theorem 3 is not analysed.
- **Photonic adaptation.** Simulation only, 2 photons, no loss or detector
  noise; the interferometer-learning loss reads exact amplitudes, which no
  detector provides. The photonic QCNN uses 300 Adam iterations (qubit: 500).
  The n = 8 conv+pool result has 3 seeds (about 2.7 h per run). Interferometer
  N_min at m = 8, 10 and the Fig. 4 analog are limited by the
  3000-iteration cap (failing runs stop at `max_iterations` with Frobenius
  distance 1e−5 to 1e−3). The Fig. 4 analog uses Haar training states, not
  the paper's weakly entangled MPS.
- **Classical baseline.** Its six features were chosen from the known phase
  diagram (order parameters), so it encodes prior physical knowledge the
  QCNN must learn; the three Hamiltonian-term features alone reach
  0.78 / 0.83 / 0.90 at n = 8. The comparison bounds what the QCNN result
  shows rather than ranking learning algorithms in general; generic features
  were not tested. It sees exact expectation values (8192-shot and
  per-state-matched shot controls: no material change).
- **Wall-clock.** Runs shared 10 CPU cores with other sessions (load up to
  about 70); timings are reported but not comparable.
- **Provenance.** All runs used an untracked paper folder on top of commit
  `bd09765` (`dirty: true` in every `run_status.json`).

## Tests

```bash
cd papers/QML_generalization_few_data
pytest -q
```

81 tests: Hamiltonian and phase labels, data loaders and seeding, the QCNN
and its loss, the gap decomposition, the compiler (including recovery of the QFT from a complete
basis near the solution), MerLin two-photon amplitudes against the permanent
formula, the classical features against dense Pauli operators, CLI flags,
and tiny end-to-end runs of every experiment type.

## Citation and License

```bibtex
@article{caro2022generalization,
  title   = {Generalization in quantum machine learning from few training data},
  author  = {Caro, Matthias C. and Huang, Hsin-Yuan and Cerezo, M. and Sharma, Kunal and Sornborger, Andrew and Cincio, Lukasz and Coles, Patrick J.},
  journal = {Nature Communications},
  volume  = {13},
  pages   = {4919},
  year    = {2022},
  doi     = {10.1038/s41467-022-32550-3}
}
```
