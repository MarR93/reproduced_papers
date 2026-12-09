# Efficient Parameter Optimisation for Quantum Kernel Alignment: A Sub-sampling Approach in Variational Training - Reproduction

> Status: Phase 08 (handoff). All planned gate-based grids ran: 5 seeds on
> ZZ, Coset and PCam SPSA (PCam stands in for BRACS), and 3 seeds for PCam
> ADAM/GD. A MerLin photonic adaptation ran 515 simulated runs over the same
> grids. The fair-baseline comparison is complete.
>
> Verdict, as qualified by the post-handoff audit (2026-12-09; see
> [Post-Audit Corrections](#post-audit-corrections-2026-12-09)): sub-kernels
> spend far fewer circuit queries per evaluation and to their stopping point (the
> query part of C2). Whether they keep accuracy at an equal executed budget is
> **unresolved**, because both arms were read at a hindsight checkpoint and the
> full-kernel trajectories are unstable. The accuracy claim (C1) is partly
> supported, with most "equivalent" cells at the ROC AUC = 1 ceiling. The
> m-independence claim (C3) is supported on a substitute test for query cost only.
> The comparison with classical methods (C6) is unresolved. The historical
> verdicts are kept below as they were issued. Decisions and evidence are in
> [`LOG.md`](LOG.md); reusable lessons are in [`INSIGHTS.md`](INSIGHTS.md).

## Reference and Attribution

- Paper: Efficient Parameter Optimisation for Quantum Kernel Alignment: A Sub-sampling Approach in Variational Training (Quantum 8, 1502, 2024)
- Authors: M. Emre Sahin, Benjamin C. B. Symons, Pushpak Pati, Fayyaz Minhas, Declan Millar, Maria Gabrani, Stefano Mensa, Jan Lukas Robertus
- arXiv: https://arxiv.org/abs/2401.02879
- Original repository: https://github.com/qiskit-community/qiskit-machine-learning/tree/IEEE2024
- DOI: inferred as 10.22331/q-2024-10-10-1502. We could not verify it: doi.org
  and the guessed Quantum page returned 404.
- License and attribution notes:
  - Quantum publishes its articles under CC BY 4.0. We could not check the
    article page itself.
  - The authors' code (`IEEE2024` branch of qiskit-machine-learning) and the
    Coset dataset (`dataset_graph7.csv`, from the QKT toolkit) are Apache-2.0.
  - The PCam substitute data is CC0 (Veeling et al., MICCAI 2018; Camelyon16).
  - The BRACS data (Brancati et al., Database 2022) was not used.
  - All code in this folder was written for this reproduction. Only the optimiser
    logic and circuit definitions follow `qiskit_algorithms`,
    `qiskit_machine_learning` and Qiskit (Apache-2.0).

## Original Paper

**Problem.** Quantum kernel alignment (QKA) trains a parameterised layer U(θ)
inside a fidelity kernel:

K_θ(x, x') = |⟨0|U(θ)†U_φ(x)†U_φ(x')U(θ)|0⟩|²

Training minimises the SVM dual objective (Qiskit `SVCLoss`). Every loss
evaluation needs the full m × m training kernel, which is O(m²) circuits.

**Method.** At each optimiser iteration, the loss is averaged over s random
sub-kernels of k ≪ m training points. After training, the full kernel at the
best parameters θ_stop trains an SVC.

**Experiments.** Three ansätze/optimiser families were run over a grid of
k ∈ {4, 8, 16, 32, full} and s ∈ {1, 4, 8}:

- **Ansätze:** Hardware Efficient (HE) and Real Amplitudes (RA).
- **Optimisers:** SPSA, ADAM and gradient descent (GD).
- **Datasets:**
  - ZZ "ad hoc": 2 qubits, m = 96;
  - Labeling Cosets with Error: 7 qubits, m = 96;
  - two BRACS breast-cancer subtype tasks on 10-dimensional GNN features with a
    10-qubit IQP map, m = 1,566 and 2,796.
- **Hardware:** one ibm_nairobi run.
- **Metrics:** test ROC AUC, weighted F1, and circuit "queries" to the stopping
  point (the lowest recorded loss).

**Main claims:**

- **C1:** sub-kernels keep ROC AUC/F1 comparable to full-kernel QKA.
- **C2:** they need far fewer queries: up to ×25 on ZZ, ×10 on Coset and
  ×1.6·10³ on BRACS.
- **C3:** k and s need not grow with m.
- **C4:** sub-kernels need more iterations.
- **C5:** this holds across ansätze and optimisers.
- **C6:** on BRACS, QKA beats an unaligned kernel and PEGASOS QKA, and is
  comparable to a GNN and the best classical kernel.
- **C7:** on hardware, the speed-up also holds in runtime.

The paper reports one value per configuration, with no spread.

## Reproduction Scope, Claims, and Deviations

**Reproduced:**

- E1–E6: the full ZZ and Coset grids. Each grid is {HE, RA} × {SPSA, ADAM, GD},
  full kernel plus 12 (k, s) cells, 5 seeds, on the original or generated data,
  with the paper's App. A optimiser settings. Labelled `paper-accurate`.
- E7–E8: the BRACS grids, run on PCam ResNet-18 + PCA(10) features at the
  paper's training sizes. Labelled `substitute-data`. The labels "AF vs D" and
  "NBU vs AFD" are only the BRACS config names: both grids run the **same PCam
  binary task** (tumour vs no tumour) at two sample sizes (1,566/275 and
  2,796/524), so they are one task, not two.
  - SPSA: 5 seeds.
  - ADAM/GD: 3 seeds (`partial`). NBU vs AFD ADAM/GD also use maxiter 100
    instead of 400.
- E11: loss curves, from the E1–E6 logs.
- A ZZ m-scaling study (m = 96 → 1,536). This substitutes for the BRACS
  evidence for C3.
- The classical kernel SVC baseline, on every dataset.
- A code-variant sweep on E4, using the sampler and switching of the authors'
  notebook.
- A MerLin photonic adaptation of E1–E8 and the scaling study.

**Not reproduced:**

- E9, PEGASOS QKA: underspecified (no θ schedule).
- The GNN baseline and the absolute BRACS values: the BRACS features are not
  available.
- E12, ibm_nairobi: the device is retired.

**Validity levels** (scale in the workflow's scientific-validity policy):

| Evidence | Level | Meaning |
|---|---|---|
| E1–E6 (ZZ, Coset) | **V1** | Full-data, multi-seed, paper-accurate reproduction. ZZ is the paper's own generated dataset. |
| E7–E8 SPSA (PCam) | **V3** | Reproduction on a substitute real dataset |
| E7–E8 ADAM/GD (PCam) | V3, reduced compute | 3 seeds; maxiter 100 for NBU vs AFD |
| C3 scaling (ZZ, m up to 1,536) | **V4** | Synthetic structural test |
| MerLin grids | not graded | An adaptation, simulated; not a reproduction |

The highest level reached is **V1**, for the primary claims C1 and C2.

**Deviations and inferred settings** (all recorded in `LOG.md`):

- **Simulator:** a vectorised numpy statevector simulator replaces Qiskit
  primitives. Every circuit is tested against Qiskit to 1e-10.
- **Optimisers:** re-implemented from `qiskit_algorithms` 0.4 and tested for
  identical trajectories.
- **Undocumented settings** (ansatz depth, feature-map reps, θ_init, splits, SVC
  C): taken from Qiskit defaults or the authors' notebook.
- **Sampling:** class-stratified, so that no sub-kernel has a single class.
- **Sub-kernel switching:** sub-kernels change once per iteration, as the paper
  text says. The authors' code switches per evaluation; that variant is reported
  separately.
- **Query convention:** queries are counted as s·k(k−1)/2 per loss evaluation.
  The paper's convention is undefined, so only speed-up ratios are compared.
- **Added controls:** the untrained kernel, the query-matched full kernel and
  the feature map alone.

## Project Layout

```text
papers/QKA_subsampling/
|-- README.md, LOG.md, INSIGHTS.md, FEEDBACK.md, VISITED_URLS.md
|-- cli.json, requirements.txt, notebook.ipynb
|-- configs/          defaults, *_original, *_pcam, *_classical, *_merlin, *_reduced, sweeps/
|-- lib/
|   |-- runner.py           train_and_evaluate: data -> kernel -> training -> evaluation -> artifacts
|   |-- circuits.py         vectorised statevector simulator (HE/RA, ZZ, covariant, IQP)
|   |-- kernel_merlin.py    MerLin photonic fidelity kernel
|   |-- kernel_training.py  SVC-dual loss on sub-kernels, query counting, stopping rule
|   |-- optimizers.py       SPSA / ADAM / GD (qiskit_algorithms semantics)
|   |-- sampling.py         class-stratified sub-kernel samplers
|   |-- evaluation.py       SVC fit, C selection, metrics, controls
|   |-- data.py, pcam_features.py, experiment_logging.py
|-- utils/            run_sweep, export_predictions, aggregate_grid, plotting,
|                     gap diagnostics, compare_merlin_with_gate, fair_comparison
|-- tests/            circuits vs Qiskit, optimisers, samplers/loss, MerLin vs Perceval, runner, configs
|-- results/          curated tables and figures per sweep (grid_table, paper_comparison, PNGs)
|-- outdir/           raw run and sweep directories (disposable)
`-- models/           .gitkeep (no trained models kept; θ trajectories live in outdir)
```

## Install and How to Run

**Start here:** [`notebook.ipynb`](notebook.ipynb) walks through the claim, the
method, known-answer checks, live reruns of stored runs, the headline
results, baselines and controls, and the photonic extension. It ends with a
claim-level verdict. It runs in about one minute on a laptop CPU.

It needs the data below and the completed sweeps in `outdir/`. `outdir/` is
ignored by the root `.gitignore`, so a fresh clone has the curated `results/`
tables but not the raw runs. Sections 6, 7 (per-seed plot), 8 (B5 per seed) and
11 (live MerLin rerun) need the E4, B5 and m4 sweeps. Section 12 (post-audit
corrections) needs the E1–E6 sweeps, every sweep's `sweep_status.json` and the
PCam feature cache. Recreate them with
`utils/run_sweep.py` (commands below and in `LOG.md`).

Rebuild and re-execute the notebook with:

```bash
.venv/bin/python papers/QKA_subsampling/utils/build_notebook.py     # writes notebook.ipynb from its cell sources
.venv/bin/python papers/QKA_subsampling/utils/execute_notebook.py   # fresh kernel; writes results/notebook_execution.json
```

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r papers/QKA_subsampling/requirements.txt
```

Build the PCam substitute features once (needs the PCam files below; downloads
the torchvision ResNet-18 weights, ~45 MB):

```bash
.venv/bin/python papers/QKA_subsampling/utils/extract_pcam_features.py
```

Quick smoke runs (seconds). Pass an absolute `--outdir`: the runtime switches
into the paper folder, so relative paths resolve against it.

```bash
# From the repo root
P=$PWD/papers/QKA_subsampling
python implementation.py --paper QKA_subsampling --help
python implementation.py --paper QKA_subsampling                      # defaults: ZZ, SPSA, HE, k=8, s=1, 5 iterations
python implementation.py --paper QKA_subsampling --config $P/configs/zz_spsa_reduced.json --outdir $P/outdir
python $P/utils/run_sweep.py $P/configs/sweeps/smoke_zz_spsa.json     # 4-run smoke sweep

# From inside papers/QKA_subsampling
python ../../implementation.py --config configs/zz_spsa_reduced.json
```

Paper grids (one run per ansatz x (k, s) x seed; a sweep writes `sweep.log`,
`sweep_status.json` and `summary.csv` under `outdir/sweep_<name>_<timestamp>/`):

```bash
python $P/utils/run_sweep.py $P/configs/sweeps/e4_coset_spsa.json   # E4, Fig. 2 lower
python $P/utils/run_sweep.py $P/configs/sweeps/e1_zz_spsa.json      # E1, Fig. 2 upper
```

MerLin photonic adaptation (Phase 4; same grids with the `mesh` ansatz):

```bash
python implementation.py --paper QKA_subsampling --config $P/configs/coset_spsa_merlin.json --subkernel-size 8 --maxiter 3 --outdir $P/outdir   # smoke
python $P/utils/run_sweep.py $P/configs/sweeps/m4_coset_spsa_merlin.json --max-parallel 3
python $P/utils/export_predictions.py $P/outdir/sweep_m4_coset_spsa_merlin_<timestamp>
python $P/utils/aggregate_grid.py $P/outdir/sweep_m4_coset_spsa_merlin_<timestamp>
python $P/utils/compare_merlin_with_gate.py      # needs all 8 MerLin and gate grid tables
```

Single runs write `outdir/run_YYYYMMDD-HHMMSS/` with `run.log`,
`run_status.json`, `config_snapshot.json`, `metrics.json`, `iterations.csv`
(recorded loss and cumulative queries per iteration) and `trajectory.npz`.

## Configuration

- `configs/defaults.json`: lightweight runnable default (ZZ, SPSA, HE, k = 8, s = 1, 5 iterations).
- `configs/{zz,coset}_{spsa,adam,gd}_original.json`: E1–E6 with the paper's App. A optimiser settings.
- `configs/bracs_{af_vs_d,nbu_vs_afd}_{spsa,adam,gd}_pcam.json`: E7–E8 on the PCam substitute (`substitute-data`).
- `configs/*_classical.json`: best classical-kernel SVC baseline. `configs/scaling_spsa_zz.json`: m-scaling study (C3 substitute).
- `configs/*_merlin.json`: MerLin photonic adaptation of the ZZ/Coset (SPSA, ADAM, GD), PCam SPSA and scaling configs (`kernel.backend = "merlin"`, ansatz `mesh`, `num_modes`, `num_photons`, `encoding_layers`, `encoding_scale`, `mixer_seeds`). `kernel.backend` is `"statevector"` (gate model, default) or `"merlin"`.
- `configs/*_reduced.json`: smoke configs. `configs/sweeps/*.json`: grid specs for `utils/run_sweep.py`.
- Key options: `training.subkernel_size` (k, or `"full"`), `training.num_subkernels` (s),
  `training.sampler` (`stratified_epoch` = paper text, `stratified_cycled` = authors' code),
  `training.switching` (`per_iteration` = paper text, `per_evaluation` = authors' code),
  `evaluation.controls` (untrained, final iterate, feature map only).
- `cli.json`: paper-specific CLI schema (authoritative list of flags). Global
  flags (`--config`, `--outdir`, `--seed`, `--dtype`, `--device`,
  `--log-level`) are injected by the shared runtime.

## Data

Data lives under the repository data root `data/QKA_subsampling/` (git-ignored).

| Dataset | Status | Path / source |
|---|---|---|
| Labeling Cosets with Error (`dataset_graph7.csv`, 128 × 14 features, ±1 labels, 64/64) | Original, verified by SHA-256 | `data/QKA_subsampling/coset_lce/` (from the authors' `IEEE2024` branch; upstream QKT toolkit, Apache-2.0) |
| ZZ "ad hoc" (Havlíček et al.) | Generated at run time, no download | `qiskit_machine_learning.datasets.ad_hoc_data` |
| BRACS GNN (HACT-Net) features | **Not available.** The features were not published, and BRACS requires registration | not obtained |
| PatchCamelyon (PCam) `valid` + `test` splits, 2 × 32,768 H&E patches (96×96×3), binary tumour label, WSI-disjoint | **`substitute-data` for BRACS**, verified by MD5 (Zenodo 2546921; data CC0) | `data/QKA_subsampling/pcam_substitute/` |

Re-acquire the Coset file with:

```bash
mkdir -p data/QKA_subsampling/coset_lce
curl -sSL -o data/QKA_subsampling/coset_lce/dataset_graph7.csv \
  https://raw.githubusercontent.com/qiskit-community/prototype-quantum-kernel-training/main/data/dataset_graph7.csv
# expected SHA-256: 357b4356a558c5b8387e9765a955327fc2786b4d231483f57b7504ca0e3788ba
```

Re-acquire the PCam substitute with (1.61 GB; the 6.42 GB train split is not needed):

```bash
D=data/QKA_subsampling/pcam_substitute; mkdir -p $D && cd $D
for f in valid_x.h5.gz valid_y.h5.gz valid_meta.csv test_x.h5.gz test_y.h5.gz test_meta.csv; do
  n=camelyonpatch_level_2_split_$f
  curl -sSL --fail --retry 3 -o $n "https://zenodo.org/api/records/2546921/files/$n/content"
done
for f in *.h5.gz; do gunzip -kf $f; done   # MD5 checksums are listed in LOG.md (Fallback run)
```

Limitation: the BRACS features cannot be provided, so the BRACS experiments
(paper Fig. 3, Tables IX–XII, PEGASOS Table I) run on PCam features instead and
are labelled `substitute-data`. PCam (lymph-node metastasis patches) is the same
domain (H&E breast-cancer histopathology) and supports the paper's training sizes
(m = 1566, 2796), but it is a different task. The paper's BRACS F1/ROC AUC values
and its GNN comparison cannot be reproduced. The 10-dimensional features replacing
the HACT-Net embeddings are frozen ImageNet ResNet-18 embeddings reduced with a
PCA fitted on each seed's training sample, then standardised
(`lib/pcam_features.py`, `lib/data.py`). See
`LOG.md` (Data Acquisition Log, Fallback run).

## Post-Audit Corrections (2026-12-09)

An adversarial review after handoff found problems in how the results are read.
No historical run, table or figure was regenerated. The results below are kept as
they were issued, and these corrections apply to them. The details and diagnostic
commands are in `LOG.md`, "Post-handoff audit corrections — 2026-12-09". Every
number here can be recomputed from tracked code and the stored runs: notebook
Section 12 covers the PCam overlap, C1 intervals, speed-ups, instability counts
and fingerprints. `utils/post_audit_diagnostics.py` covers the run inventory,
checkpoint selection, the executed-budget B3 rebuild, the exploratory
fixed-budget table and the MerLin `FidelityKernel` check, and writes CSVs to
`results/post_audit/`.

- **PCam is one task.** E7 ("AF vs D") and E8 ("NBU vs AFD") use the same
  feature file, the same PCam label (1 = tumour tissue in the patch centre),
  the same training pool (8,192 patches from PCam `valid`) and the same test
  pool (4,096 from PCam `test`). They differ only in sample size. Per seed they
  share 510–541 of 1,566 training points and 32–38 of 275 test points, which is
  what independent random draws from the same pools give. The same holds for m7
  and m8. Count them as one task at two sample sizes, not as two tasks.
- **The stopping point is chosen in hindsight.** θ_stop is the iterate with the
  lowest recorded training loss over the whole run. For sub-kernels, each
  recorded loss is measured on that iteration's random subsets, so the minimum
  is taken over losses of different objectives. Against the deterministic
  full-kernel objective, the selected sub-kernel iterate falls at the 12–55th
  percentile on ZZ (Spearman ρ 0.09–0.50) and at the median at Coset k = 4, but
  in the top 3–23 % at Coset k ≥ 8 (ρ 0.70–0.98). Accuracies at θ_stop are
  therefore not a comparable checkpoint rule across arms.
- **"Queries to stop" is a hindsight prefix, not executed cost.** Every run
  executed all its iterations, and its executed cost is larger. Example: E4 HE seed 0,
  where the full kernel executed 5,472,000 queries but 1,928,880 up to θ_stop.
  Median per-cell speed-ups on E1–E6 are 17.7 to the stopping point (> 1 in
  134/144 cells), 29.2 on executed training cost (144/144) and 27.4 when the final
  full-kernel evaluation is added. The query reduction holds under every
  definition, but the definitions must not be mixed.
- **The full-kernel trajectories are unstable** at the paper's SPSA settings.
  Over the 20 E1/E4 SPSA full-kernel runs:
  - 8/20 have a last-50 mean loss above the first recorded loss;
  - 17/20 fail the specified stability criterion. That criterion, from the
    follow-up protocol in `LOG.md`, requires the deterministic last-50 mean loss
    to stay within min + 10 % × (first − min).

  The three that pass are Coset RA runs that settle smoothly, at about 3.2. For E4 HE seed 0, the final iterate scores 0.47
  ROC AUC against 0.98 at θ_stop. The cause (learning rate, perturbation size or
  parameter count) is not established.
- **C1 qualification.** 43 of the 48 cells counted "equivalent" have a paired
  bootstrap CI of exactly [0, 0]: both arms scored ROC AUC = 1 on every seed and
  test point. These runs are valid. The interval only resamples observed zeros,
  though, so it does not estimate how often the arms would differ on new seeds or
  data. With 5 seeds and no observed failure, a per-seed failure rate up to about
  45 % is still consistent at 95 %. Read these cells as "no observed difference
  at the ceiling", not as a bounded difference.
- **C2 qualification.** The 138/144 count compares sub-kernels with B3, which
  takes the full-kernel trajectory at the sub-kernel's hindsight-prefix budget.
  B3 therefore inherits the hindsight checkpoint and the full-kernel instability.
  Rebuilt on executed budgets (still with the minimum-loss rule), 80 of the 89
  informative cells have an interval that includes 0. 43 more cells sit at the
  ceiling. The direction of an exploratory comparison that uses the latest
  iterate within a fixed budget depends on the optimiser and the budget (see
  `LOG.md`). The query saving is supported; accuracy at an equal executed budget
  is **unresolved**.
- **C3 qualification.** The scaling evidence supports the query-cost part (k and
  s fixed while m grows). Its accuracy part uses the same hindsight checkpoint.
- **Code provenance.** The 18 gate-based and classical sweeps (E1–E8, C3, the
  E4 code variant and B5) recorded code fingerprint `173b01dd09cc…` over 33
  paths. The current code gives
  `ea1d3015d41f…` over 43 paths, of which 10 are MerLin files added later. The 33
  remaining current files hash to `02153145ef60…`, not `173b…`. Assuming the same
  hashing procedure, at least one input differs, either a file's content or the
  set of paths. Which inputs changed cannot be established: `lib/runner.py`,
  `cli.json` and `configs/defaults.json` were modified later, but modification
  times neither prove they changed nor exclude other files. The historical source
  cannot be recovered, because no copy or per-file hash exists. The 12 live E4
  reruns in the notebook agree with the stored runs. That shows **present
  reproducibility** of those runs under the current code, not historical
  provenance. The MerLin sweeps match the current fingerprint.
- **Run count.** The 1,730 validated runs sit in **27** sweep directories, not 21:
  20 QKA grids (1,410 runs), 2 scaling sweeps (150), the E4 code variant (120) and
  4 classical B5 sweeps (20). All 1,710 runs with trajectories store one parameter
  vector per iteration, with strictly increasing costs. Excluded: the smoke sweep
  (4 runs), the notebook reruns (14) and other smoke and pilot runs (10).
- **MerLin report.** `FidelityKernel` computes |⟨s|U(x)U(x')†|s⟩|². That matches
  its output to numerical precision, but its docstring states
  |⟨s|U(x')†U(x)|s⟩|². This is a documentation-versus-implementation mismatch,
  not an unexplained numerical defect (see
  [`ACTION_REQUIRED_SEND_TO_MERLIN_TEAM.md`](ACTION_REQUIRED_SEND_TO_MERLIN_TEAM.md)).

**Prospective follow-up.** `LOG.md` records a follow-up protocol designed
*after* this audit. It is not preregistered, and the historical experiments were
not run under it. It compares the full kernel against k = 8, s = 1 on Coset, HE,
SPSA under a 10⁶ training-query allowance. Both arms are read at the latest
iterate within that allowance, after the same learning-rate tuning on validation
data. It has not been run.

## Results Obtained and Comparison with the Paper

All numbers are test ROC AUC (`predict_proba`, the authors' convention) at the
paper's stopping point (first iteration with the lowest recorded training loss),
mean ± std over seeds. Labels follow the repository's scope convention:
`paper-accurate` (paper hyperparameters, original or generated data, 5 seeds),
`substitute-data` (PCam instead of BRACS), `partial` (reduced compute: 3 seeds,
and maxiter 100 instead of 400 for NBU vs AFD ADAM/GD). Paper values come from
App. E (Tables III–VIII, X, XII; `results/paper_tables.csv`). The paper reports a
single value per cell with no spread.

"Equivalent" uses the rule fixed before any run: the paired 95 % bootstrap CI
(seeds × test points) of the sub-kernel minus the full kernel lies inside
±0.02 ROC AUC and ±0.05 F1. Speed-up is the per-cell median over seeds of
full-kernel queries / sub-kernel queries to the stopping point, counting
s·k(k−1)/2 fidelity circuits per loss evaluation.

| Dataset | Optimiser | Ansatz | Scope | Full kernel (ours) | Full (paper) | Sub-kernel cells (ours) | Sub-kernel (paper) | Equivalent cells | Untrained kernel | Speed-up (ours) | Speed-up (paper) |
|---|---|---|---|---|---:|---|---|---:|---:|---|---|
| ZZ | SPSA | HE | paper-accurate, 5 seeds | 0.997 ± 0.003 | 0.98 | 0.959–1.000 | 0.960–1.000 | 3/12 | 0.927 | 0.7–857.6 | 0.4–457.4 |
| ZZ | SPSA | RA | paper-accurate, 5 seeds | 1.000 ± 0.000 | 0.98 | 0.959–1.000 | 0.865–0.990 | 1/12 | 0.954 | 0.6–1162.7 | 0.3–171.4 |
| ZZ | ADAM | HE | paper-accurate, 5 seeds | 0.945 ± 0.087 | 0.985 | 0.943–0.996 | 0.915–0.985 | 0/12 | 0.927 | 0.2–75.6 | 2.0–101912.0 |
| ZZ | ADAM | RA | paper-accurate, 5 seeds | 0.960 ± 0.050 | 0.91 | 0.945–0.978 | 0.850–0.985 | 0/12 | 0.954 | 3.5–928.9 | 0.0–3018.2 |
| ZZ | GD | HE | paper-accurate, 5 seeds | 1.000 ± 0.000 | 0.98 | 0.948–1.000 | 0.850–0.990 | 5/12 | 0.927 | 0.6–513.2 | 0.5–2554.5 |
| ZZ | GD | RA | paper-accurate, 5 seeds | 1.000 ± 0.000 | 0.98 | 0.958–1.000 | 0.810–0.990 | 4/12 | 0.954 | 1.1–875.4 | 0.3–987.9 |
| Coset | SPSA | HE | paper-accurate, 5 seeds | 0.994 ± 0.011 | 1.0 | 0.747–1.000 | 0.694–1.000 | 0/12 | 0.731 | 0.5–722.5 | 0.5–837.0 |
| Coset | SPSA | RA | paper-accurate, 5 seeds | 1.000 ± 0.000 | 1.0 | 0.918–1.000 | 0.616–1.000 | 9/12 | 0.891 | 1.3–866.1 | 0.5–480.6 |
| Coset | ADAM | HE | paper-accurate, 5 seeds | 1.000 ± 0.000 | 1.0 | 0.959–1.000 | 0.694–1.000 | 6/12 | 0.731 | 1.8–585.8 | 0.9–408.8 |
| Coset | ADAM | RA | paper-accurate, 5 seeds | 1.000 ± 0.000 | 1.0 | 0.952–1.000 | 0.722–1.000 | 8/12 | 0.891 | 0.8–485.8 | 0.5–201.7 |
| Coset | GD | HE | paper-accurate, 5 seeds | 1.000 ± 0.000 | 1.0 | 0.770–1.000 | 0.490–1.000 | 9/12 | 0.731 | 1.6–1251.0 | 0.5–1315.1 |
| Coset | GD | RA | paper-accurate, 5 seeds | 1.000 ± 0.000 | 1.0 | 0.906–1.000 | 0.702–1.000 | 9/12 | 0.891 | 1.4–904.8 | 0.5–260.9 |
| AF vs D (PCam) | SPSA | HE | substitute-data, 5 seeds | 0.829 ± 0.017 | 0.793 | 0.816–0.818 | 0.774–0.793 | 0/4 | 0.814 | 1396.9–30740.9 | 61.6–494.2 |
| AF vs D (PCam) | SPSA | RA | substitute-data, 5 seeds | 0.831 ± 0.018 | 0.745 | 0.823–0.829 | 0.773–0.789 | 2/4 | 0.831 | 3663.3–52993.3 | 67.5–583.1 |
| AF vs D (PCam) | ADAM | HE | substitute-data, partial, 3 seeds | 0.841 ± 0.010 | 0.791 | 0.822–0.824 | 0.777–0.789 | 0/4 | 0.823 | 1257.4–25529.1 | 45.6–361.1 |
| AF vs D (PCam) | ADAM | RA | substitute-data, partial, 3 seeds | 0.837 ± 0.009 | 0.774 | 0.827–0.842 | 0.770–0.791 | 0/4 | 0.844 | 4734.0–61999.2 | 63.0–580.3 |
| AF vs D (PCam) | GD | HE | substitute-data, partial, 3 seeds | 0.836 ± 0.003 | 0.775 | 0.820–0.821 | 0.751–0.789 | 0/4 | 0.823 | 3381.3–72940.2 | 42.3–351.8 |
| AF vs D (PCam) | GD | RA | substitute-data, partial, 3 seeds | 0.843 ± 0.013 | 0.783 | 0.827–0.842 | 0.767–0.795 | 1/4 | 0.844 | 4151.1–72940.2 | 19.8–149.2 |
| NBU vs AFD (PCam) | SPSA | HE | substitute-data, 5 seeds | 0.838 ± 0.022 | 0.844 | 0.831–0.833 | 0.833–0.843 | 3/4 | 0.831 | 5502.0–134068.0 | 174.3–1382.5 |
| NBU vs AFD (PCam) | SPSA | RA | substitute-data, 5 seeds | 0.836 ± 0.021 | 0.83 | 0.831–0.836 | 0.831–0.841 | 4/4 | 0.833 | 4171.6–71768.8 | 194.8–1593.0 |
| NBU vs AFD (PCam) | ADAM | HE | substitute-data, partial, 3 seeds | 0.835 ± 0.026 | 0.834 | 0.835–0.837 | 0.826–0.850 | 4/4 | 0.834 | 9044.9–263302.6 | 43.1–365.0 |
| NBU vs AFD (PCam) | ADAM | RA | substitute-data, partial, 3 seeds | 0.837 ± 0.028 | 0.83 | 0.834–0.843 | 0.830–0.848 | 3/4 | 0.838 | 6817.6–239740.4 | 111.2–895.9 |
| NBU vs AFD (PCam) | GD | HE | substitute-data, partial, 3 seeds | 0.844 ± 0.017 | 0.822 | 0.834–0.835 | 0.835–0.839 | 0/4 | 0.834 | 9356.8–263302.6 | 42.1–355.4 |
| NBU vs AFD (PCam) | GD | RA | substitute-data, partial, 3 seeds | 0.835 ± 0.024 | 0.833 | 0.837–0.838 | 0.834–0.843 | 4/4 | 0.838 | 10175.5–357821.4 | 111.9–862.8 |

Source: [`results/statistics_summary.md`](results/statistics_summary.md) (also
lists the feature-map-only and classical-SVC controls). Per-cell tables:
`results/<sweep>/grid_table.md` and `results/<sweep>/paper_comparison.md`. Figures
(each titled with its scope label): `results/<sweep>/grid_comparison.png` (ours vs
paper per cell), `results/<sweep>/loss_curves.png` (Figs. 4–7 analogue),
`results/e[1-6]_*/accuracy_vs_queries.png` (query-matched control),
[`results/c3_scaling_zz_spsa/scaling.png`](results/c3_scaling_zz_spsa/scaling.png).

![Coset SPSA, ours vs paper](results/e4_coset_spsa/grid_comparison.png)

**Paper item by paper item.**
[`results/results_tables.md`](results/results_tables.md) is generated by
`utils/build_results_tables.py` from the CSVs above. It has one row per paper
table and ansatz, with these columns: paper value, reproduced value, delta,
metric agreement, trend agreement, claim support, seeds and comment. A MerLin
table with the hardware-aware fields follows it.

Agreement rules, applied the same way to every row:

- **Metric agreement:** a cell agrees when |paper − ours| ≤ max(2 std, 0.02).
- **Trend agreement:** Spearman ρ of per-cell speed-ups, paper against ours.

In summary:

- **ZZ/Coset:** 6 of 12 rows agree on the metric in ≥ 75 % of cells. The other 6
  agree in 38–69 % of cells. Every one of the 12 rows agrees on the speed-up
  trend (ρ = 0.73–0.99).
- **PCam NBU vs AFD:** every cell agrees, and ρ ≥ 0.80.
- **PCam AF vs D:** 0–2 of 5 cells agree. PCam scores higher than the paper's
  BRACS values. The speed-up ranking still matches (ρ = 1.00), but our speed-ups
  are 30–100× larger (gap G1 in `LOG.md`: the paper's BRACS query column follows
  a different, inconsistent convention).

**Sweep completeness.** Every planned grid sweep is a `COMPLETE SWEEP`. Each
one's expected runs were all observed, with validated terminal status and
metrics:

| Grid | Runs (observed / expected) |
|---|---|
| E1–E6 | 130/130 each |
| E7, E8 SPSA | 50/50 each |
| E7, E8 ADAM/GD | 30/30 each |
| C3 scaling | 75/75 |
| E4 code variant | 120/120 |
| MerLin m1–m6 | 65/65 each |
| MerLin m7, m8 | 25/25 each |
| MerLin mc3 | 75/75 |
| Classical B5 | 5/5 per dataset |

Coverage is checked by `utils/fair_comparison.py`.

The evaluation protocol is the same everywhere:

- **Metric:** test ROC AUC, higher is better.
- **Checkpoint:** the first iteration with the lowest recorded training loss.
- **Aggregation:** mean ± std over seeds. Paired 95 % bootstrap CIs are taken
  over seeds × test points.
- **Tie rule:** ±0.02 ROC AUC and ±0.05 F1.

Every (k, s) cell is listed in its `results/<sweep>/grid_table.md`, not only the
best one. No grid selects a winning configuration.

**Findings by claim, as issued at handoff** (details, commands and counts in
`LOG.md`, "Statistics summary" and "Claim and experiment status after Phase 3").
The C1–C3 statements below are qualified by the
[Post-Audit Corrections](#post-audit-corrections-2026-12-09):

- **C1, sub-kernel accuracy comparable to the full kernel: partially supported.**
  The full kernels reproduce the paper (ZZ 0.997–1.000 vs 0.98; Coset 0.994–1.000
  vs 1.0), except ZZ ADAM, which is unstable across seeds. For k ≥ 8 on ZZ and Coset,
  sub-kernel means are 0.94–1.00 and reliably below the full kernel in only 2 of
  108 cells. But with 32-point test sets, equivalence within ±0.02 is shown in
  only 48/108 cells. At k = 4 sub-kernels are often worse (16/36 cells reliably
  lower). The paper's large Coset k ≤ 8 drops (down to 0.49) are not reproduced;
  most of them match our runs read at the paper's shorter effective training (≤ 150
  iterations, inferred from its query counts). On PCam, the larger sample ("NBU vs
  AFD") is equivalent in 18/24 cells and the smaller ("AF vs D") in 3/24. At both
  sample sizes of this single PCam task, the untrained kernel, the feature map
  alone and a tuned classical SVC score the same, so PCam does not test whether
  sub-sampled training learns anything.
- **C2, far fewer circuit queries: supported in trend; magnitudes partially.**
  Sub-kernels reach the stopping point with orders of magnitude fewer queries, and
  strictly beat the full kernel given the same (or a smaller) query budget in
  117/144 ZZ/Coset cells. With the 21 ties at ROC AUC ≈ 1.0, they match or beat it
  in 138/144. ZZ/Coset SPSA speed-ups fall inside our seed range in 46/48 cells. Speed-ups
  below 1 (s·k ≥ 128) occur in our runs and in the paper. The BRACS speed-ups
  cannot be compared exactly: the paper's BRACS query column is internally
  inconsistent and appears to count about m·k queries per evaluation. Under that
  convention our PCam per-seed values span 13–17,475 against the paper's 20–1,593.
- **C3, k and s can stay fixed as m grows: supported on a substitute test.** ZZ
  with m = 96 → 1536 (×16): k = 16, s = 1 queries to stop grow ×1.4, against ×194
  for the full kernel, with ROC AUC ≥ 0.977 throughout. The paper's BRACS evidence
  cannot be tested.
- **C4, sub-sampling needs more iterations: partially supported** (SPSA/ADAM on
  ZZ/Coset yes; GD and PCam no).
- **C5, holds across ansätze and optimisers: partially supported.**
- **C6, QKA vs QFK, PEGASOS QKA and classical kernels on BRACS: unresolved.** On
  the PCam substitute there is no separation between QKA, the untrained kernel and
  the classical SVC. PEGASOS QKA is not implemented (underspecified). The GNN
  baseline is not available.
- **C7, ibm_nairobi hardware: not tested** (device retired).

Absolute PCam metrics are not comparable to the paper's BRACS values. PCam F1 is
≈ 0.75 against the paper's ≈ 0.82; the classical baseline on the same features
also scores 0.75, so this is a property of the data.

## Fair Baselines

**What the paper compares.** The paper compares QKA with itself: it claims that
training on random sub-kernels costs far fewer circuit queries for the same
accuracy. Its baseline, full-kernel QKA (B1), differs from the method only in k
and s, so it is the right control. That baseline was reproduced in every grid.
We also ran three controls on the same runs:

- **B2:** the untrained kernel;
- **B3:** the full kernel stopped at the same query budget;
- **B4:** the feature map without the trainable layer.

The paper's classical kernel SVC protocol (B5) ran on the same splits. PEGASOS
QKA (underspecified in the paper) and the GNN baseline (BRACS features
unavailable) could not be run. The decision rules are in `LOG.md` "Phase 5
Comparison Plan": a ±0.02 ROC AUC tie tolerance and 5 seeds.

Outcomes as issued at handoff; see
[Post-Audit Corrections](#post-audit-corrections-2026-12-09) for the
qualifications to C1–C3.

| Claim | Outcome | Evidence |
|---|---|---|
| C1, accuracy kept | partially supported | k ≥ 8 cells on ZZ/Coset (E1–E6): 48/108 shown equivalent, 2/108 reliably lower; k = 4: 16/36 lower. On PCam every kernel, trained or not, scores the same. For the MerLin Coset kernel, which needs real alignment, k ≤ 16 fails. |
| C2, fewer queries | supported | Sub-kernels match or beat the query-matched full kernel (B3) in 138/144 cells (117 strictly better, 21 tied at ≈ 1.0). Median speed-up > 1 in 134/144 cells. Same in the MerLin grids. |
| C3, k and s independent of m | supported on a substitute | ZZ, m = 96 → 1536: full-kernel queries ×194, k = 16 queries ×1.75; accuracy equal at m = 1536. |
| C6, QKA vs QFK / classical / PEGASOS / GNN | unresolved | On PCam, trained QKA, the untrained feature map and the classical SVC lie within 0.017 ROC AUC. PEGASOS and GNN are missing. |

This reproduction makes no quantum-advantage claim, and the paper does not make
one either. QKA beats the classical SVC on ZZ (0.95–1.00 vs 0.82) and Coset (≈
1.00 vs 0.94), but those labels were generated from quantum feature maps. On the
real substitute data the two are tied.

**Wall-clock** (Apple M4, shared CPU, median per run):

- **m = 96:** sub-kernel runs are no faster (6–100 s against 4–111 s), because
  the final full-kernel evaluation dominates.
- **m = 1,566–2,796:** they are 40–130× faster (11–221 s against 450–9,800 s).

The query savings become time savings only for large training sets.

Full table: [`results/fair_comparison.md`](results/fair_comparison.md). Figure:
[`results/fair_comparison.png`](results/fair_comparison.png).

![Test ROC AUC against training queries to stop](results/fair_comparison.png)

## Photonic Assessment and MerLin Extension

**Translation status: `MERLIN_IMPLEMENTATION`.** The paper contributes a training
procedure: the SVC-dual loss is estimated from random sub-kernels, then the full
kernel is used at θ_stop. That procedure only needs a trainable fidelity kernel.
`lib/kernel_merlin.py` replaces the qubit kernel with a photonic one and leaves
the rest of the pipeline unchanged. That includes the data, splits, seeds,
SPSA/ADAM/GD, the k/s grids, the stopping rule, query counting and the controls.

The photonic state is |ψ(x;θ)⟩ = P₂(x) W₁ P₁(x) W₀ V(θ) |s⟩:

- **V(θ):** a trainable rectangular MZI mesh, the analogue of the paper's ansatz,
  applied before the feature map as in the paper.
- **W₀, W₁:** fixed MZI meshes with seeded random phases.
- **P₁, P₂:** phase shifters carrying the features.
- **|s⟩:** n photons on the even modes.

The kernel is the overlap |⟨ψ(x)|ψ(x')⟩|², computed from MerLin Fock-space
amplitudes. It equals the probability that threshold detectors click exactly on
the input modes of the inversion circuit U(x')†U(x), so no postselection is
needed beyond the lossless photon count. Tests check both statements against
Perceval to 1e-10.

The adaptation is labelled `MerLin adaptation`. It is not a reproduction of the
paper, and its results are simulated (lossless, analytic, no shots), not run on
hardware.

| Dataset | Modes | Photons | Fock dim | Mesh params (gate HE / RA) | Phase scale |
|---|---:|---:|---:|---|---:|
| ZZ | 4 | 2 | 10 | 12 (16 / 8) | 2.0 |
| Coset | 7 | 4 | 210 | 42 (56 / 28) | 2.0 |
| PCam | 10 | 5 | 2002 | 90 (80 / 40) | 0.4 |

The comparison criteria were fixed before launch:

1. the photonic full kernel is within ±0.05 ROC AUC of the gate full kernel;
2. the fraction of k ≥ 8 cells reliably below the full kernel is within ±0.25 of
   the gate fraction;
3. every photonic sub-kernel speed-up is > 1.

Five of the eight gate grids also miss criterion 3.

Formal outcomes under these criteria:

- **"Behaviour preserved, absolute accuracy differs":** m1 and m3 (ZZ SPSA, GD).
- **"Not preserved":**
  - m2 (ZZ ADAM): one cell has a speed-up of 0.6;
  - m4–m6 (Coset): fail criterion 2, and m4 also fails criterion 3.
- **"Preserved":** m7 and m8 (PCam).

Full table:
[`results/merlin_vs_gate.md`](results/merlin_vs_gate.md).

| Grid (5 seeds) | Full kernel ROC AUC, MerLin / gate | Untrained, MerLin / gate | Sub-kernel cells ROC AUC (MerLin) | Speed-up range (MerLin) | Outcome |
|---|---|---|---|---|---|
| ZZ SPSA / ADAM / GD | 0.765 / 0.764 / 0.766 vs 0.998 / 0.953 / 1.000 | 0.761 / 0.940 | 0.76–0.81, never reliably lower | 0.6–1000 | sub-sampling harmless; photonic kernel does not fit ZZ and training does not help |
| Coset SPSA / ADAM / GD | 0.952 / 0.814 / 0.996 vs 0.997 / 1.000 / 1.000 | 0.486 / 0.811 | k = 32: 0.56–0.96; k ≤ 16: mostly 0.47–0.58 | 1.0–3200 | **not preserved**: k ≤ 16 stays at chance |
| PCam AF vs D, SPSA | 0.826 vs 0.830 | 0.823 / 0.823 | 0.817–0.826 | 1.5·10³–2.7·10⁴ | preserved (nothing is learned, as with gates) |
| PCam NBU vs AFD, SPSA | 0.840 vs 0.837 | 0.837 / 0.832 | 0.834–0.840 | 2.8·10³–4.8·10⁴ | preserved (nothing is learned, as with gates) |
| ZZ scaling, m = 96 → 1536 | 0.765 → 0.880 | — | k = 16: 0.78 → 0.88 | full-kernel queries ×134 (2.6 M → 346 M); k = 16 flat (26–254 k) | C3 preserved ([figure](results/mc3_scaling_zz_spsa_merlin/scaling.png)) |

What this shows:

- **The query savings (C2, C3) carry over unchanged.**
- **The accuracy claim (C1) carries over only where the kernel needs little
  alignment** (ZZ, PCam).
- **Coset is the one task where the photonic kernel starts at chance** (untrained
  0.49) **and must be trained to 0.95–1.00.** There, sub-kernels with k ≤ 16 fail
  and k = 32 loses 0.02–0.10. A diagnostic
  ([`full_kernel_loss.csv`](results/m4_coset_spsa_merlin/full_kernel_loss.csv))
  shows that k ≤ 16 sub-kernel training barely lowers the full-kernel loss (48.1 →
  46–48), whereas gate sub-kernels lower it from about 40 to about 5. The failure
  is in optimisation progress.
- **This is the hardest C1 test in the reproduction.** It suggests that sub-kernel
  accuracy depends on how much alignment the kernel needs.
- **One photonic layout was used, chosen before any run and not tuned.**


## Hardware-Aware Settings

All MerLin results are **simulated** (merlinquantum 0.4.2, which reports `__version__` 0.4.1; exact SLOS amplitudes,
CPU, complex128). None is hardware-validated.

- **Detector:** ideal threshold detectors, no loss. The kernel entry is the
  probability that the detectors click on exactly the input modes of U(x')†U(x).
- **Postselection:** none. Without loss, that click pattern is exact.
- **Shots:** none (analytic probabilities).
- **Gradients:** SPSA perturbations, and ADAM/GD forward finite differences, as
  in the gate runs.
- **Encoding:** phase shifters in two layers, placed as in "Photonic Assessment".
- **Seeds:** 0–4 everywhere.

| Sweep | Modes | Photons | Input state | Fock dim | Mesh params | Phase scale | Median wall, full-kernel run | Median wall, sub-kernel run | CPU-h (all runs) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| m1 ZZ SPSA | 4 | 2 | 1010 | 10 | 12 | 2.0 | 7.5 s | 8.1 s | 0.15 |
| m2 ZZ ADAM | 4 | 2 | 1010 | 10 | 12 | 2.0 | 16.6 s | 26.0 s | 0.52 |
| m3 ZZ GD | 4 | 2 | 1010 | 10 | 12 | 2.0 | 17.1 s | 31.9 s | 0.57 |
| m4 Coset SPSA | 7 | 4 | 1010101 | 210 | 42 | 2.0 | 8.8 s | 25.8 s | 0.48 |
| m5 Coset ADAM | 7 | 4 | 1010101 | 210 | 42 | 2.0 | 141 s | 267 s | 8.33 |
| m6 Coset GD | 7 | 4 | 1010101 | 210 | 42 | 2.0 | 152 s | 267 s | 8.35 |
| m7 PCam AF vs D SPSA | 10 | 5 | 1010101010 | 2002 | 90 | 0.4 | 1141 s | 72 s | 2.65 |
| m8 PCam NBU vs AFD SPSA | 10 | 5 | 1010101010 | 2002 | 90 | 0.4 | 1280 s | 20 s | 2.10 |
| mc3 ZZ scaling | 4 | 2 | 1010 | 10 | 12 | 2.0 | 10.0 s | 7.5 s | 0.18 |

Source: [`results/merlin_hardware_report.csv`](results/merlin_hardware_report.csv)
and `LOG.md` "Phase 4 hardware-aware report".

Timings are indicative only: runs shared a 10-core CPU with other sweeps. The
per-run timer excludes host sleep.

What real hardware would change:

- Each kernel entry would be estimated from inversion-circuit shots, so it
  carries sampling noise.
- With photon loss, the kernel would come from n-click post-selected counts.
  This is not modelled.
- Simulation cost grows with the Fock dimension C(M+n−1, n). Storing all m states
  is fine up to m ≈ 3,000 at 10 modes and 5 photons.

## Limitations

- BRACS features are unavailable; E7/E8 run on PCam ResNet-18 + PCA(10) features
  (`substitute-data`). E7 and E8 are one PCam task at two sample sizes, not two
  tasks. PCam is easier in ROC AUC (≈ 0.83) and harder in F1 than the
  paper's BRACS numbers, and every kernel, trained or not, scores about the same on
  it.
- E7/E8 with ADAM and GD use 3 seeds (`partial`); NBU vs AFD ADAM/GD also use
  maxiter 100 instead of 400 (full-kernel runs would take 2.4–4 h each).
- ZZ/Coset test sets have 32 points, which makes ±0.02 equivalence hard to
  establish even when means agree. Most cells counted equivalent sit at the
  ROC AUC = 1 ceiling, where the bootstrap interval is degenerate.
- Every accuracy is read at a hindsight checkpoint (lowest recorded loss), and
  the full-kernel SPSA trajectories are unstable. Accuracy at an equal executed
  budget is unresolved.
- The code fingerprint of the gate-based sweeps does not match the current code,
  and the historical source cannot be recovered (see Post-Audit Corrections).
- The paper reports one run per cell, no spread, and an undefined query
  convention. Its BRACS query table is internally inconsistent. Our query counts
  follow an explicit convention, and the paper-compatible conventions are reported
  separately in `results/gap_diagnosis/`.
- Inferred settings (ansatz depth, feature-map details, θ_init, splits, SVC C)
  follow the authors' code or library defaults (see `LOG.md`, Reproducibility
  Assessment).
- Not run: PEGASOS QKA (E9, underspecified) and the ibm_nairobi hardware runs
  (E12, device retired).
- MerLin adaptation: simulation only, with no loss, distinguishability or shot
  noise. One universal mesh replaces the HE/RA ansätze. PCam ADAM/GD were not run
  photonically (90 parameters × finite differences on 1,566–2,796 points). The
  photonic feature map is a new map, so absolute ROC AUC differs from the gate
  kernels on ZZ.
- MerLin issues (merlinquantum 0.4.2, `__version__` 0.4.1; details in `LOG.md`):
  - `add_angle_encoding` ignores `scale` when the name prefix ends in a digit;
  - `FidelityKernel` computes |⟨s|U(x)U(x')†|s⟩|², not the
    |⟨s|U(x')†U(x)|s⟩|² its docstring states.

  Neither affects the results: we avoid the first and do not use the second.

## Tests

```bash
cd papers/QKA_subsampling
pytest -q
```

The tests check every circuit against Qiskit statevectors, the SPSA/ADAM/GD
re-implementations against `qiskit_algorithms` trajectories, the SVC loss against
Qiskit's `SVCLoss`, the samplers, query counting, configs and end-to-end runs.
`tests/test_kernel_merlin.py` checks the photonic kernel against Perceval and
against threshold detection of the input pattern, and runs the MerLin backend end
to end.

## Citation and License

```bibtex
@article{sahin2024qka_subsampling,
  title   = {Efficient Parameter Optimisation for Quantum Kernel Alignment: A Sub-sampling Approach in Variational Training},
  author  = {Sahin, M. Emre and Symons, Benjamin C. B. and Pati, Pushpak and Minhas, Fayyaz and Millar, Declan and Gabrani, Maria and Mensa, Stefano and Robertus, Jan Lukas},
  journal = {Quantum},
  volume  = {8},
  pages   = {1502},
  year    = {2024}
}
```
