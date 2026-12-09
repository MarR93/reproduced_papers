# Insights: Sub-sampled Quantum Kernel Alignment (arXiv:2401.02879)

Durable lessons from this reproduction. Evidence and numbers are in `README.md`,
`results/` and `LOG.md`.

## Scientific findings

- **Sub-kernel training saves queries reliably; its accuracy at an equal
  budget is unresolved** (post-handoff audit, 2026-12-09).
  - Against the query-matched full kernel, sub-kernels (k ≥ 4) beat or tie it in
    138/144 ZZ/Coset cells. That control uses hindsight-prefix budgets and an
    unstable full-kernel trajectory. On executed budgets, 80 of 89 informative
    cells include 0.
  - Equivalence within ±0.02 ROC AUC is shown in 48/108 cells with k ≥ 8. 43 of
    them sit at the ROC AUC = 1 ceiling with a degenerate [0, 0] interval.
    k = 4 is often worse.
- **Accuracy depends on how much alignment the kernel needs.**
  - When the untrained kernel is already good (ZZ, PCam, gate-based Coset with
    RA), sub-sampling is harmless, but training also adds little.
  - When the kernel starts at chance (photonic Coset, untrained 0.49), sub-kernels
    with k ≤ 16 barely lower the full-kernel loss (48 → 46–48), while full-kernel
    training reaches 0.95–1.00.
  - Test this before relying on small k for a new kernel family.
- **Query savings are not time savings at small m.**
  - At m = 96, the final full-kernel evaluation and the extra iterations dominate:
    sub-kernel runs are no faster.
  - At m ≈ 1,500–2,800 they are 40–130× faster.
- **The cost of sub-kernel training is flat in m.** On ZZ, m = 96 → 1,536: k = 16
  queries to stop grow ×1.4–1.75, against ×194 for the full kernel, and the
  photonic kernel behaves the same. That supports the paper's "k, s independent of
  m" argument on a substitute.
- **Synthetic kernel benchmarks favour quantum kernels by construction.** ZZ "ad
  hoc" and Coset labels come from quantum feature maps. A tuned classical SVC
  scores 0.82 and 0.94 there, which says nothing about real data. On PCam, every
  kernel ties.

## Baseline and control lessons

- **Always evaluate the untrained kernel (θ_init) and the feature map alone.**
  - Several paper cells, and all PCam cells, are explained by "training barely
    mattered".
  - Without these controls, "sub-sampling preserves accuracy" cannot be told
    apart from "nothing was learned".
- **Store θ trajectories.** A query-matched full-kernel control then costs no
  extra runs. Define its budget on *executed* cost, and read both arms with the
  same rule (the latest iterate within the budget), not at a hindsight minimum.
  Record which parameter vector each logged row refers to: here ADAM logs the
  point before each update, while SPSA and GD log the point after it.
- **Use a substitute dataset only with headroom.** Before running grids on it,
  check that trained, untrained and classical models are separated. PCam
  ResNet-18 + PCA(10) features do not separate them.
- **A substitute dataset does not inherit the original task structure.** Mapping
  two BRACS tasks onto PCam gave the same binary task twice, at two sample
  sizes. Count it once.
- **Fingerprint code per file.** A single hash over many files can show that the
  code changed but not what changed. Store per-file hashes, or a committed
  revision, with every sweep.
- **Plan for small test sets.** With 32-point test sets, ±0.02 equivalence is
  rarely provable even when means agree. Use paired bootstrap CIs over seeds ×
  test points, and report "not shown equivalent" separately from "worse".

## Metric and protocol pitfalls

- **Check an undefined cost unit numerically.**
  - The paper's ZZ/Coset counts fit `N·k² − k`: the full square, diagonal
    included.
  - Its BRACS counts fit about `c·m·k`, and its s = 4 query entries contradict its
    own speed-ups by a factor of about s.
  - Compare only speed-up ratios, and report the convention you used.
- **The "lowest recorded loss" stopping rule is noise-driven for sub-kernels.**
  Each recorded loss is computed on different data, so runs can stop near θ_init.
  It is also a hindsight rule for every arm. Its cost to the stop is a prefix of
  what was executed. Report the final iterate and the untrained kernel alongside,
  and use a budget-based or validation-based checkpoint for comparisons.
- **When the sub-kernel changes matters for gradients.** Changing sub-kernels
  between the evaluations of one SPSA or finite-difference step (as the authors'
  code does) mixes data changes into the gradient. For ADAM/GD forward
  differences at 1e-10, this makes the gradient meaningless. Fix the sub-kernels
  within an iteration.
- **The paper's large Coset k ≤ 8 drops** are largely reproduced by reading our
  runs at the paper's implied shorter training (≤ 150 iterations, inferred from
  its query counts). Effective training length is a hidden variable in
  single-run tables.

## Photonic translation (MerLin)

- **A trainable photonic fidelity kernel maps naturally.** Use a trainable MZI
  mesh, then phase encodings interleaved with fixed seeded meshes. The kernel is
  the Gram matrix of `QuantumLayer` FOCK amplitudes, |⟨ψ(x)|ψ(x')⟩|².
  - This needs O(m) state simulations instead of O(m²) inversion circuits.
  - It equals threshold detection of the input pattern on U(x')†U(x).
- **Use `ComputationSpace.FOCK` for fidelities.** `UNBUNCHED` drops bunched
  intermediate amplitudes, which contribute to the overlap. `papers/QK_LSTM`
  found the same.
- **Test every photonic kernel against Perceval** (an explicit SLOS amplitude of
  |s⟩ through U(x')†U(x)). This found two silent MerLin issues (merlinquantum
  0.4.2):
  - `add_angle_encoding` drops `scale` when the name ends in a digit. Use
    letter-only prefixes, or apply the scale to the inputs.
  - `FidelityKernel` computes |⟨s|U(x)U(x')†|s⟩|², not the documented
    |⟨s|U(x')†U(x)|s⟩|². Check its definition before using it.
- **Fixed meshes stay reproducible** with `add_entangling_layer(trainable=False,
  seed=...)`, independent of the torch global seed. Copying θ into the layer's
  single trainable tensor under `torch.no_grad()` is enough for SPSA and
  finite-difference optimisers.
- **Layout choice matters.** A photonic map that is not the label-generating
  qubit map fits ZZ poorly (0.77). Fix the layout before any run, and report it as
  a new feature map, not as a translation of the qubit kernel.

## Engineering heuristics

- **Simulate the data-independent part once.** U(θ)|0⟩ (or V(θ)|s⟩) does not
  depend on the data. Batching only the feature map over samples made 10-qubit
  kernels at m = 2,796 cheap enough for 5-seed grids on a laptop CPU.
- **Re-implement optimisers line by line from `qiskit_algorithms`** when you need
  per-iteration hooks, and test for identical trajectories. Qiskit's SPSA makes
  3 evaluations per iteration (2 perturbed plus 1 callback), and that third
  evaluation counts as queries.
- **Time with an in-process `perf_counter` per run.** Laptop sleep inflated one
  sweep's elapsed time from about 15 min to 6 h.
- **Pin `torch<2.13` with a matching `torchvision`** for `merlinquantum` 0.4.x,
  and `scikit-learn<1.11` for `SVC(probability=True)`.

## Open directions

- Find the k at which photonic Coset sub-kernel training starts working
  (k ∈ {32, 48, 64}), and whether other mesh layouts or a larger s help.
- Add shot noise and loss (with n-click postselection) to the photonic kernel.
  Both change the query cost and the noise in the sub-kernel loss.
- Find a real-data task where trained and untrained kernels differ, to test C1
  and C6 properly. Add PEGASOS on that task.
