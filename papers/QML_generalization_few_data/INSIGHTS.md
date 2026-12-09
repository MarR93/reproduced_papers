# INSIGHTS — Generalization in QML from few training data (Caro et al. 2022)

Durable lessons from this reproduction, for future work on quantum-data
classifiers, generalization bounds and unitary learning. Evidence for each
point is in `LOG.md` and `README.md`.

## Implementation pitfalls

- **Compiler objective.** With computational-basis training states, the
  paper's phase-blind risk `1 − |⟨Uψ|Vψ⟩|²` cannot determine the unitary:
  each basis state leaves a free output phase, so a diagonal-phase family of
  wrong circuits fits perfectly (0/48 successes, even with a complete basis;
  e.g. `V → V·exp(iθZ₀)` absorbed into the first gate). A phase-sensitive
  objective (qFactor on Σ⟨Vψ|Uψ⟩) fixes this, but it uses relative phases of
  different target states that independent state pairs do not provide: it
  solves compiling from phase-consistent columns of U, a different task from
  learning from state pairs. Say so whenever it is used. For Haar or MPS
  inputs the two objectives give the same first-order identifiability.
- **Training-point margin.** "Training points away from the phase boundaries"
  with margin 0.5 removes almost all trivial-phase points of the cluster model
  (P ≈ 1.5 % per point). Check the class coverage of small training sets
  before reading accuracies, and do not attribute a missing class to the
  model before checking `train_class_counts`.
- **Train/test distribution mismatch.** Drawing training points with a
  boundary margin and test points uniformly makes the reported gap include a
  shift term (here +0.02–0.03, flat in N) that dominates at large N. Either
  sample both splits from the same law or report the in-distribution gap on
  test points that satisfy the training rule (`utils/gap_decomposition.py`).
- **Frobenius success metric.** The paper's ‖U−V‖²_F < 1e−5 is squared and
  not normalized by d (our phase-optimal `2d − 2|Tr(U†V)|` matches it);
  Haar-average infidelity ≈ F/(d+1). A fixed threshold of 1e−5 becomes a
  precision test (≈ 1e−8 infidelity at n = 10) near the optimizer's stopping
  tolerance; report test infidelity next to the success count.
- **Ground-state degeneracy.** In symmetry-broken phases the solver returns
  one vector of a near-degenerate ground space, which need not be the same
  across solver calls; a stand-alone n = 12 recomputation moved test losses by
  up to 5e−4, while rescoring through the runs' own loader matched exactly.
  Cache states, or rescore through the same loader, when exact re-scoring
  matters.
- **Bit order.** Keep one big-endian convention (qubit 0 = most significant
  bit) for states, Pauli strings and photonic register splits; test Pauli
  expectations against dense Kronecker operators.
- **MerLin models and `torch.func`.** MerLin layers do not respond to
  `torch.func.functional_call`; checkpoint and restore through a flat
  parameter vector copied in place.

## Optimizer and trainability behaviour

- QCNN with Adam (lr 0.01) and with SPSA give the same test accuracy within
  seed std; the optimizer substitution is safe for generalization claims.
- At n = 16, about 1 in 3 seeds ends at training accuracy ≈ 0.76 (a whole
  phase wedge assigned to SPT), with the lowest training loss of its sweep
  and still descending at iteration 500. The Eq. 12 loss (probability of the
  label outcome) with an argmin decision rule does not track training errors
  above zero loss; the paper's unspecified misclassification term may exist
  for this reason. Report training accuracy with the loss, and seeds
  separately.
- Fixed-layout circuits from random gates fit QFT compiling only at n = 3
  (n = 4 already stalls at objective ≈ 1e−2). Without a structure search
  (VAns), compiling studies need a near-solution initialization, which acts
  as a strong prior (Haar N_min falls to 1 at n ≥ 7): label it a substitute.
- A fixed layout that contains the exact target makes N_min a property of
  the ansatz: check identifiability before comparing N_min with a
  structure-search paper. A Jacobian rank at the solution is local,
  first-order evidence only (and unreliable where the target is a singular
  point of the parametrization); an explicit alternative circuit that fits
  the training data is the stronger, constructive evidence of
  non-identifiability.
- Random-initialized MZI meshes behave the same way on a phase-sensitive
  objective (1/8 successes at m = 4).

## Generalization-bound checks

- The √(T/N) bound is an upper bound with unknown constants: a gap curve
  below it is consistent with it whatever its slope, so fitted exponents are
  descriptive. Reported exponents were −0.4 to −0.8 (3 of 6 intervals include
  0); removing the shift term gives −1.0 to −2.3 from 2–4 nested N values.
  Neither tests the rate.
- Increasing T (shared 5 → unshared 19 blocks; photonic 120 → 2016 phases)
  did not increase the gap measurably: the T-dependence is not observable at
  these sizes. Do not present flat-in-T gaps as confirming the bound's T
  scaling.
- The reported gap at N = 19 is 0.033 for n = 8, 12, 16 (in-distribution
  0.014 / 0.010 / 0.009). With 3 seeds the paired n = 8 − 16 difference is
  +0.005 ± 0.025 (t over seeds); paired contrasts between n values are small
  and of both signs. Equality would need more seeds and a pre-declared
  equivalence margin. Resampling test points cannot substitute for seeds:
  with 3 seeds a seed-and-point bootstrap is narrower than a t-interval
  over seeds and should be read as optimistic.

## Baseline fairness

- The paper's QCNN task is easy for a classical learner given a handful of
  local expectation values (order parameters): an 81-parameter MLP has a
  higher mean test accuracy than the QCNN at every (n, N) (resolved in 3 of
  10) and a smaller gap; the three Hamiltonian-term features alone suffice
  for most of it. Any claim that a
  quantum model "generalizes from few data" on quantum phase data should be
  paired with such a local-observable baseline.
- Caveat: these features use knowledge of the phase diagram; a fairer next
  step would be generic features (all 1- and 2-body Paulis, or classical
  shadows), which also tests learnability without prior physics.
- Shot noise at 8192 shots per observable changes classical accuracy by
  ≤ 0.001: exact features are not the source of the classical edge.

## Photonic translation considerations

- Loading an n-qubit state as one photon per register of 2^(n/2) modes keeps
  quantum data but maps qubit locality onto mode-index bits. Convolutions on
  adjacent modes then mix the least significant qubit of each register, not
  neighbouring spins; the hierarchical photonic QCNN lost 0.2–0.3 accuracy
  against the qubit QCNN, the dense interferometer about 0.1.
- Two-photon unitary learning: one generic Haar two-photon state supplies
  ≈ 2D − 2 real constraints (D = C(m+1, 2)), more than the m² mesh phases,
  so N = 1 already generalizes. The Fig. 4 "N = 1 fails" contrast needs
  low-entanglement training families (product-like two-photon states), not
  Haar states.
- Fock-basis vs Haar inputs reproduce the Fig. 3a contrast photonically
  (N_min 16 vs 3 at m = 10).
- `QCNNClassifier` costs grow steeply with pooling levels (≈ 2.7 h per
  300-iteration run at 32 modes, 2 levels); plan photonic QCNN studies at
  ≤ 16–32 modes.

## Useful patterns

- Pair systems by seed (same training points) and use a paired t-interval
  with an explicit tie tolerance; unpaired comparisons drown in the seed
  variance of few-data training (std up to 0.2).
- Cache large ground-state test sets once (n = 16, 10000 states, 5.2 GB) and
  stream them; regenerate small splits on the fly from the run seed.
- Let a sweep coordinator retry transient file reads; synced folders produce
  rare `Errno 60` timeouts.

## Open directions

- Theorem 3 (K-dependence): per-gate diamond-norm changes are stored in each
  QCNN `metrics.json` (`gate_changes_diamond`) but not analysed.
- n ≥ 20 compiling and n = 32 QCNN need MPS simulation.
- A locality-preserving photonic encoding for QConv layers.
