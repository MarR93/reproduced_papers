# Action Required: Send to MerLin Team

## Summary

We found two silent problems in `merlinquantum` 0.4.2 (the module reports
`__version__` 0.4.1):

1. `CircuitBuilder.add_angle_encoding` ignores `scale` when the encoding name ends
   in a digit. This is a confirmed bug, with a minimal reproduction below.
2. `FidelityKernel` computes |⟨s|U(x)U(x')†|s⟩|², but its docstring states
   |⟨s|U(x')†U(x)|s⟩|². The two differ by up to 0.59 on the docstring circuit.
   This is a confirmed mismatch between documentation and implementation. The
   implemented quantity is a valid fidelity kernel, but of the states U(x)†|s⟩,
   not of the documented feature map.

We also report:

- the `FidelityKernel` docstring example does not run;
- the documentation does not say which computation space gives a true fidelity;
- the package version string is stale;
- a suggestion: a faster amplitude-based mode for trainable fidelity kernels.

## Context

This comes from a reproduction of Sahin et al., "Efficient Parameter
Optimisation for Quantum Kernel Alignment: A Sub-sampling Approach in
Variational Training" (Quantum 8, 1502, 2024; arXiv:2401.02879). The paper
trains a quantum fidelity kernel on random sub-kernels.

The MerLin adaptation replaces the qubit kernel with a photonic trainable
fidelity kernel |⟨ψ(x;θ)|ψ(x';θ)⟩|², where:

- |ψ(x;θ)⟩ = P₂(x) W₁ P₁(x) W₀ V(θ)|s⟩;
- V(θ) is a trainable MZI mesh;
- W₀, W₁ are fixed seeded meshes;
- P₁, P₂ are phase encodings.

There are three layouts: 4 modes / 2 photons, 7 / 4, and 10 / 5. In all, 515
simulated runs were made, with training sets of up to m = 2,796.

Kernels are the most common MerLin use in our reproductions. Both problems give
plausible kernels that differ from what the user asked for, with no error, so a user without an independent
reference would not notice. We found them only because every kernel was tested
against Perceval to 1e-10 (`tests/test_kernel_merlin.py`).

Environment for all items:

- `merlinquantum` 0.4.2 (`merlin.__version__` = "0.4.1"), `perceval-quandela`
  1.3.1;
- torch 2.12.1, Python 3.12.4, macOS (Apple M4, CPU).

## Items to Send

### High — CircuitBuilder: `add_angle_encoding` ignores `scale` when the name ends in a digit

- **Type:** bug (confirmed).
- **What happened:** with `add_angle_encoding(name="px0", scale=2.0)`, the
  layer behaves exactly as if `scale=1.0`. With `name="px"`, the same call
  applies the scale correctly. No warning or error is raised.
- **Probable cause** (from reading `merlin/builder/circuit_builder.py`; not
  confirmed by a fix):
  - `add_angle_encoding` stores the scale under the full name: line 405,
    `self._angle_encoding_scales.setdefault(name, {})`.
  - The input parameter prefix is registered after `_deduce_prefix` strips
    trailing digits (lines 111–126), so `"px0"` becomes `"px"`.
  - `angle_encoding_specs` (line 1076) then looks scales up by that stripped
    prefix, finds none, and falls back to scale 1.
- **Evidence:**
  - Minimal reproduction (deterministic; run once on 2026-11-10):

    ```python
    import merlin as ml, torch

    def amps(name, scale):
        b = ml.CircuitBuilder(n_modes=2)
        b.add_angle_encoding(modes=[0], name=name, scale=scale)
        b.add_entangling_layer(trainable=False, seed=7, name="w")
        layer = ml.QuantumLayer(
            input_size=1, builder=b, input_state=[1, 0], n_photons=1,
            measurement_strategy=ml.MeasurementStrategy.amplitudes(
                computation_space=ml.ComputationSpace.FOCK))
        with torch.no_grad():
            return layer(torch.tensor([[0.7]]))

    print(torch.allclose(amps("px0", 2.0), amps("px", 1.0)))  # True: scale dropped
    print(torch.allclose(amps("px0", 2.0), amps("px", 2.0)))  # False
    ```

  - Output: `px scale 1 = px0 scale 2 = [-0.3901-0.7560j, -0.5200-0.0768j]`,
    while `px scale 2 = [0.1886-0.8295j, -0.3483-0.3937j]`.
  - In the reproduction, the first photonic kernel (prefixes `px0`, `px1`)
    disagreed with the Perceval reference by up to 0.54. It agreed to 1e-10
    after switching to letter-only prefixes.
- **Why it matters:**
  - Names like `x0` and `layer1` are natural choices for multi-layer encodings
    (data re-uploading).
  - Feature bandwidth is a key hyperparameter of photonic kernels and
    classifiers. Silently using scale 1 changes the model and its results with
    no visible symptom.
- **Suggested action:**
  - Store and look up scales under the same key, either the deduced prefix
    everywhere or the full name everywhere.
  - Raise an error when two encodings collapse onto the same deduced prefix.
  - Add a regression test with a digit-suffixed name and scale ≠ 1.

### High — FidelityKernel: the implementation and the docstring define different kernels

- **Type:** documentation-versus-implementation mismatch (confirmed). This item
  was first filed as a probable numerical bug with an unknown cause. It was
  reframed on 2026-12-09, after the cause was identified.
- **What happened:** `FidelityKernel` documents the fidelity kernel
  |⟨s|U(x')†U(x)|s⟩|² (docstring, `merlin/algorithms/kernels.py` line 1745). Its
  computation builds `U(x1) @ U†(x2)` (lines 1014 and 1385), that is
  |⟨s|U(x)U(x')†|s⟩|². On the docstring's own circuit, its output differs from
  the documented quantity, computed directly with Perceval, by up to 0.59.
- **Check:** on the circuit and points below, |⟨s|U(x)U(x')†|s⟩|², computed with
  an explicit 2 × 2 permanent, matches `FidelityKernel` to numerical precision
  (max |diff| 0.0000). The documented formula, swapped features and rescaled
  features do not (run on 2026-12-09; recompute with
  `papers/QKA_subsampling/utils/post_audit_diagnostics.py fidelity-kernel`). This also explains the earlier probes:
  - The circuit is `Circuit(2) // PS(X0) // BS() // PS(X1) // BS()`, with input
    |1,1⟩ and three 2-D points.
  - Ruled out: `force_psd=False` gives the same matrix; swapping the feature
    order does not explain it (max |diff| 0.36).
  - On a `CircuitBuilder` circuit ending in phase shifters, `FidelityKernel`
    returned an all-ones matrix. With U = P(x)V, the product U(x)U(x')† =
    P(x)P(x')† is diagonal, so the implemented kernel is 1 for every pair.
  - Appending a fixed beam splitter W changed its values. W cancels in the
    documented U(x')†U(x), but not in the implemented U(x)U(x')† =
    W·V(x)V(x')†·W†.
- **Evidence:**
  - Reproduction script (run twice on 2026-11-10, identical output):

    ```python
    import numpy as np, torch, perceval as pcvl
    from perceval.components import BS, PS
    from merlin.algorithms.kernels import FidelityKernel, FeatureMap

    def circuit(x=None):
        p0 = pcvl.P("X0") if x is None else float(x[0])
        p1 = pcvl.P("X1") if x is None else float(x[1])
        return pcvl.Circuit(2) // PS(p0) // BS() // PS(p1) // BS()

    X = np.array([[0.1, 0.4], [1.3, -0.7], [2.2, 0.9]])
    K = FidelityKernel(FeatureMap(circuit(), input_size=2, input_parameters="X"),
                       input_state=[1, 1], force_psd=False)(torch.tensor(X)).numpy()

    backend, s = pcvl.BackendFactory.get_backend("SLOS"), pcvl.BasicState([1, 1])
    def fidelity(a, b):
        U = (np.array(circuit(b).compute_unitary()).conj().T
             @ np.array(circuit(a).compute_unitary()))
        backend.set_circuit(pcvl.Unitary(pcvl.Matrix(U))); backend.set_input_state(s)
        return abs(backend.prob_amplitude(s)) ** 2
    K_ref = np.array([[fidelity(a, b) for b in X] for a in X])
    ```

  - Off-diagonal entries:

    | Pair | `FidelityKernel` | Perceval, documented definition |
    |---|---:|---:|
    | (0, 1) | 0.3765 | 0.2057 |
    | (0, 2) | 0.1752 | 0.7702 |
    | (1, 2) | 0.0262 | 0.0009 |

  - The same reference method agrees to 1e-10 with an independent computation
    of the overlap, from Gram matrices of `QuantumLayer` FOCK amplitudes
    (`papers/QKA_subsampling/tests/test_kernel_merlin.py`).
- **Uncertainty:** we cannot tell which of the two is intended. If the
  implementation is intended, the docstring is wrong. If the docstring is
  intended, the operator order in the computation is reversed. Either way, users
  following the docstring get a kernel of a different feature map from the one
  they described.
- **Why it matters:** `FidelityKernel` is MerLin's high-level kernel primitive.
  Kernel papers (QSVM, kernel alignment, kernel-based LSTMs) are reproduced with
  it. A user who designs the feature map from the docstring gets a kernel of a
  different map, and that difference carries straight into SVC accuracy. We did
  not use it.
- **Suggested action:**
  - Decide which definition is intended, and make the docstring and the code
    agree.
  - Add a test that compares `FidelityKernel` with the explicit Perceval overlap
    of the documented definition on a few random circuits, input states and
    points.

### Medium — FidelityKernel / FeatureMap: the docstring example does not run

- **Type:** missing documentation (confirmed).
- **What happened:** the docstring example of `FidelityKernel` raises
  `TypeError: FeatureMap.__init__() missing 1 required keyword-only argument:
  'input_parameters'`.
  - The example is `FeatureMap(circuit, ["X"])`.
  - The actual signature is `FeatureMap(circuit=None, input_size=None, *,
    builder=None, experiment=None, input_parameters, ...)`, so `["X"]` is taken
    as `input_size`.
- **Evidence:** `merlin/algorithms/kernels.py`, the `FidelityKernel` docstring
  "Examples" section (around line 1790). Running it as written gives the error
  above.
- **Why it matters:** the first example a user copies fails. The fix
  (`input_size=2, input_parameters="X"`) is not obvious from the error message.
- **Suggested action:** update the example to the current signature, and run
  docstring examples in CI (for example with `pytest --doctest-modules` or a
  docs build step).

### Medium — Kernels documentation: which computation space gives a true fidelity

- **Type:** missing documentation.
- **What happened:** a correct state-overlap kernel needs the full Fock space of
  the intermediate states. In this reproduction:
  - it is computed from `MeasurementStrategy.amplitudes(ComputationSpace.FOCK)`;
  - the result equals the probability that ideal threshold detectors click on
    exactly the input modes of the inversion circuit U(x')†U(x);
  - both statements were tested against Perceval to 1e-10.

  With `UNBUNCHED`, bunched intermediate amplitudes are dropped, although they
  contribute to the overlap. The documentation does not say which space a user
  should choose for a fidelity.
- **Evidence:**
  - `papers/QKA_subsampling/tests/test_kernel_merlin.py`
    (`test_kernel_equals_threshold_detection_of_input_pattern` and the Perceval
    reference tests).
  - An independent reproduction in this repository, `papers/QK_LSTM` (root
    README note), found that `FidelityKernel` in `UNBUNCHED` space is
    renormalised and asymmetric, while `FOCK` gives the true fidelity.
- **Why it matters:** two independent reproductions hit the same question. A
  wrong choice gives a valid-looking kernel matrix with the wrong values.
- **Suggested action:** add a short "fidelity kernels" section to the docs:
  - which computation space gives the true overlap;
  - the threshold-detector interpretation;
  - what changes with loss: n-click postselection would be needed.

### Low — Packaging: `merlin.__version__` is stale

- **Type:** bug (confirmed).
- **What happened:** the installed distribution is `merlinquantum` 0.4.2
  (`pip show merlinquantum`), but `import merlin; merlin.__version__` returns
  `"0.4.1"`.
- **Evidence:** `.venv/bin/python -c "import merlin; print(merlin.__version__)"`
  prints `0.4.1`, while `pip show merlinquantum` prints `Version: 0.4.2`. Both
  were run in the same environment on 2026-11-10.
- **Why it matters:** bug reports and run logs record the wrong version, and
  readers cannot tell which release a result used. This report had to state both.
- **Suggested action:** derive `__version__` from package metadata
  (`importlib.metadata.version("merlinquantum")`) or from a single
  build-time source.

### Low — Kernels: add an amplitude-Gram mode for trainable fidelity kernels

- **Type:** improvement.
- **What happened:** kernel alignment re-evaluates the full kernel at every
  optimiser step. Building it from the m state vectors, as the Gram matrix of
  `QuantumLayer` FOCK amplitudes, costs O(m) state simulations plus one matrix
  product. The inversion-circuit route costs O(m²) circuit simulations.
- **Evidence:** this reproduction built the kernel this way
  (`papers/QKA_subsampling/lib/kernel_merlin.py`) for m = 1,566 and 2,796
  points. That is 10 modes and 5 photons, Fock dimension 2,002.
  - A full-kernel SPSA run took about 1,100–1,300 s median (lossless
    simulation, shared CPU).
  - The result equals the inversion-circuit fidelity to 1e-10.
- **Why it matters:** trainable photonic kernels at realistic m are only
  practical in simulation with this route. Users currently have to build it
  themselves from `QuantumLayer` outputs.
- **Suggested action:** offer a `FidelityKernel` mode, or a helper, that
  computes the kernel from amplitudes, with trainable parameters exposed. Keep
  the inversion-circuit mode for hardware and shot-based estimation, where the
  amplitude route does not apply.
