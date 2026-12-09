# Action Required: Send to MerLin Team

## Summary

Reproducing a QCNN-on-quantum-data paper with `merlin.models.QCNNClassifier`
(merlinquantum 0.4.2) surfaced five items:

- There is no supported way to swap the classifier's classical readout
  (Medium).
- MerLin layers lose their gradient path under `torch.func.functional_call`
  (Medium).
- `merlin.__version__` reports the wrong version (Low).
- The hierarchical QCNN runs slowly beyond 16–32 modes (Low).
- The hierarchical QCNN classifies quantum phases poorly under amplitude
  encoding (Low; a scientific observation, not a defect).

None of these blocked the reproduction, but each cost time, required reading
MerLin source code, or affects how users should port qubit QCNNs.

## Feedback source

All items come directly from using MerLin in this reproduction's Phase 4
(photonic adaptation, 2026-12-08). No item is second-hand. The evidence for
each item is:

- **Code workarounds:** `lib/qcnn_merlin.py` (readout replacement) and
  `lib/training.py` (flat parameter vector instead of `functional_call`).
- **Probes:** recorded in `LOG.md`, "Photonic Translation Assessment". These
  cover the per-step cost at n = 6–12, the `functional_call` gradient path
  and the source files inspected.
- **Validated sweeps:** run timings and accuracies in `outdir/sweeps/merlin_*`,
  summarised in `LOG.md`, "Phase 4 execution notes" and "Phase 4
  hardware-aware reporting", and in `results/phase5_comparison_controls.md`.
- **Direct check (2026-12-08):** the package metadata versus
  `merlin.__version__`.

## Context

Paper: Caro et al., "Generalization in quantum machine learning from few
training data" (Nat. Commun. 13, 4919, 2022). The paper trains a qubit QCNN
on ground states of a cluster Hamiltonian and bounds its generalization gap
by the number of trainable gates.

The photonic adaptation works as follows:

- Each n-qubit ground state is loaded as a two-photon state into
  `QCNNClassifier`: one photon per register of 2^(n/2) modes, FOCK space,
  photon-number-resolving detection.
- The adaptation was run at n = 6, 8, 10, i.e. 16, 32, 64 modes.
- The paper's theory counts the *quantum* trainable parameters `T`, so every
  trainable parameter had to be photonic. That meant replacing the built-in
  classical `Linear` readout.

Environment: Python 3.12.4, merlinquantum 0.4.2, Perceval 1.3.1, PyTorch on an
Apple M4 CPU, one thread per run.

## Items to Send

### Medium — `QCNNClassifier`: no supported way to choose the readout or document the internals

- **Type:** missing documentation / improvement.
- **What happened:**
  - `QCNNClassifier` always ends in a trainable classical `Linear` readout.
  - To get an all-photonic model with a fixed outcome grouping, we overwrote an
    internal attribute after construction:
    `classifier.layers.Readout = ml.ModGrouping(dense_outcomes, 4)`, using
    `classifier.layers.QDense.output_size`.
  - Finding this required reading `merlin/models/qcnn.py`. The cookbook does not
    document three things:
    - how amplitude encoding of an input state vector is done;
    - how QPool recombines the measured branches;
    - which attribute holds the readout.
- **Evidence:**
  - `papers/QML_generalization_few_data/lib/qcnn_merlin.py`, lines 24–25 and
    117–118.
  - `LOG.md`, "Photonic Translation Assessment", MerLin APIs paragraph.
  - The patched model trains and passes tests: `tests/test_merlin.py`
    (four-outcome probabilities with gradients, seeding and parameter round
    trip).
- **Why it matters:**
  - Many quantum-data and theory-driven studies need every trainable parameter
    to be quantum (parameter counting, generalization bounds, ablations).
  - Patching `layers.Readout` relies on internals that may change silently
    between versions.
- **Suggested action:**
  - Add a constructor argument such as `readout="linear" | "grouping" | nn.Module`.
  - Add a short documentation section on `QCNNClassifier` internals: encoding,
    QConv/QPool semantics, outcome ordering, and the fact that FOCK space is
    fixed.

### Medium — MerLin layers: no gradient through `torch.func.functional_call`

- **Type:** API confusion (probable MerLin limitation; root cause not
  isolated).
- **What happened:**
  - Our training loop restores checkpoints and evaluates losses through
    `torch.func.functional_call(model, params, ...)`.
  - For the MerLin models, the output did not depend on the supplied parameter
    tensors (no gradient path). Our reading is that MerLin layers do not read
    their parameters by module attribute lookup at forward time.
  - We switched to copying a flat parameter vector in and out of
    `model.parameters()` in place.
- **Evidence:**
  - `LOG.md`, "Photonic Translation Assessment", probes (2026-12-08).
  - Workaround in `papers/QML_generalization_few_data/lib/training.py`:
    `parameter_vector`, `load_parameter_vector`.
  - Observed with `QCNNClassifier` and `QuantumLayer` on merlinquantum 0.4.2.
  - Not reduced to a minimal script; uncertain whether all layer types are
    affected.
- **Why it matters:**
  - `functional_call` is the standard PyTorch route for functional training,
    meta-learning, per-sample gradients and `torch.func` transforms.
  - The failure is silent: no error is raised, gradients are simply absent or
    wrong.
- **Suggested action:**
  - Confirm with a minimal test.
  - Either make MerLin layers read parameters through the module (so
    `functional_call` works), or document the limitation and raise a clear
    error.

### Low — Packaging: `merlin.__version__` reports 0.4.1 for merlinquantum 0.4.2

- **Type:** bug.
- **What happened:**
  - `python -c "import merlin, importlib.metadata as m; print(merlin.__version__, m.version('merlinquantum'))"`
    prints `0.4.1 0.4.2`.
- **Evidence:**
  - Reproduced on 2026-12-08 in the repository venv.
  - Also noted in `LOG.md`, "Photonic Translation Assessment".
- **Why it matters:** run provenance recorded from `merlin.__version__` names
  the wrong release.
- **Suggested action:** derive `__version__` from package metadata, or update
  it at release time.

### Low — `QCNNClassifier`: cost grows steeply with modes and pooling levels

- **Type:** pain point / improvement. Possibly expected given the size of the
  Fock space; not profiled.
- **What happened:**
  - Per 64-sample training step with default stages, the cost was:

    | Qubits | Modes | Time per step |
    |---|---|---|
    | n = 6 | 16 | 0.3 s |
    | n = 8 | 32 | 4.7 s |
    | n = 10 | 64 | 70 s |
    | n = 12 | 128 | > 10 min |

  - With two pooling levels at 32 modes, one 300-iteration run took 161–167
    minutes, single thread.
  - A dense-only interferometer at 64 modes (2016 phases) took 10–13 minutes per
    run.
  - So the pooling branches, not the mode count alone, dominate the cost.
- **Evidence:**
  - `LOG.md`, "Photonic Translation Assessment" (probes) and "Phase 4
    hardware-aware reporting".
  - Run timings: `run_status.json` of
    `outdir/sweeps/merlin_qcnn_n8_20261208-180819/`.
  - The machine was shared, so absolute times are inflated. The ratio between
    the two models was measured under the same conditions.
- **Why it matters:**
  - It limits the hierarchical photonic QCNN to about 32 modes in practice.
  - The paper's sizes (n = 16, i.e. 512 modes) are out of reach.
- **Suggested action:**
  - Profile QPool branch handling, e.g. batching branches into one simulation
    instead of looping.
  - Document expected cost scaling in the `QCNNClassifier` docstring.

### Low — `QCNNClassifier`: weak accuracy of the hierarchical model on quantum phase data (observation)

- **Type:** other (scientific observation; not a defect).
- **What happened:** on 4-phase classification of two-photon-encoded cluster
  ground states, comparing test accuracies:

  | Model | Test accuracy | Notes |
  |---|---|---|
  | Hierarchical conv+pool QCNN | 0.45–0.60 | 32–36 phases |
  | Dense universal interferometer | 0.62–0.76 | |
  | Qubit QCNN | 0.72–0.89 | |
  | 81-parameter classical MLP on six local observables | 0.79–0.94 | |

  - The conv+pool convolutions act on adjacent mode indices. Under this
    encoding, those correspond to bits of the qubit index, not neighbouring
    spins.
- **Evidence:**
  - `papers/QML_generalization_few_data/README.md`, "Photonic Assessment and
    MerLin Extension" and "Fair Baselines".
  - `results/phase5_comparison_controls.md`.
  - 5 seeds (3 at n = 8).
- **Why it matters:** users porting qubit QCNNs to `QCNNClassifier` with
  amplitude-encoded quantum data should not expect locality-based inductive
  bias to carry over.
- **Suggested action:** a documentation note on which encodings preserve
  locality for QConv. This would be useful in the photonic QCNN examples.
