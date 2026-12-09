"""Photonic (MerLin) fidelity kernel of the Phase 4 adaptation.

The reference is independent of the MerLin amplitude path: Perceval computes
each circuit unitary U(x) from the builder's circuit, and SLOS gives the
probability of detecting the input state at the output of U(x')^dag U(x).
"""

from __future__ import annotations

import json
from copy import deepcopy
from itertools import product

import numpy as np
import perceval as pcvl
import pytest
import torch
from common import PROJECT_DIR, REPO_ROOT, load_runtime_ready_config
from lib.kernel_merlin import MerlinFidelityKernel, alternating_input_state

from runtime_lib.config import deep_update

ZZ_LAYOUT = {
    "num_modes": 4,
    "num_photons": 2,
    "encoding_layers": [[0, 1], [0, 1]],
    "encoding_scale": 2.0,
    "mixer_seeds": [1001, 1002],
}
COSET_LAYOUT = {
    "num_modes": 7,
    "num_photons": 4,
    "encoding_layers": [list(range(0, 14, 2)), list(range(1, 14, 2))],
    "encoding_scale": 2.0,
    "mixer_seeds": [1001, 1002],
}


def _perceval_unitaries(kernel, prepared, theta):
    circuit = kernel._builder().to_pcvl_circuit()
    names = [parameter.name for parameter in circuit.get_parameters()]
    theta_names = [name for name in names if name.startswith("theta")]
    input_names = [name for name in names if name.startswith("enc")]
    assert len(theta_names) == theta.size and len(input_names) == prepared.shape[1]
    for name, value in zip(theta_names, theta, strict=True):
        circuit.param(name).set_value(float(value) % (2 * np.pi))
    unitaries = []
    for row in prepared:
        for name, value in zip(input_names, row, strict=True):
            circuit.param(name).set_value(float(value) % (2 * np.pi))
        unitaries.append(np.array(circuit.compute_unitary()))
    return unitaries


def _inversion_distribution(unitary_left, unitary_right, input_state):
    """Output distribution of U_right^dag U_left on ``input_state`` (SLOS)."""
    backend = pcvl.BackendFactory.get_backend("SLOS")
    backend.set_circuit(
        pcvl.Unitary(pcvl.Matrix(unitary_right.conj().T @ unitary_left))
    )
    backend.set_input_state(pcvl.BasicState(input_state))
    return backend.prob_distribution()


@pytest.mark.parametrize("layout", [ZZ_LAYOUT, COSET_LAYOUT], ids=["zz", "coset"])
@pytest.mark.parametrize("trainable_mesh", [True, False])
def test_kernel_matches_perceval_inversion_circuit(layout, trainable_mesh):
    rng = np.random.default_rng(5)
    kernel = MerlinFidelityKernel(**layout, trainable_mesh=trainable_mesh)
    num_features = 1 + max(max(layer) for layer in layout["encoding_layers"])
    features = rng.uniform(0, 2 * np.pi, (5, num_features))
    theta = rng.uniform(-np.pi, np.pi, kernel.num_parameters)
    prepared = kernel.prepare(features)
    unitaries = _perceval_unitaries(kernel, prepared, theta)
    reference = np.ones((5, 5))
    for i, j in product(range(5), repeat=2):
        backend = pcvl.BackendFactory.get_backend("SLOS")
        backend.set_circuit(
            pcvl.Unitary(pcvl.Matrix(unitaries[j].conj().T @ unitaries[i]))
        )
        state = pcvl.BasicState(kernel.input_state)
        backend.set_input_state(state)
        reference[i, j] = abs(backend.prob_amplitude(state)) ** 2
    np.testing.assert_allclose(kernel.matrix(prepared, theta), reference, atol=1e-10)
    np.testing.assert_allclose(
        kernel.matrix(prepared[:2], theta, prepared[2:]), reference[:2, 2:], atol=1e-10
    )


def test_kernel_equals_threshold_detection_of_input_pattern():
    """Summing all Fock outcomes whose click pattern equals |s> gives K."""
    rng = np.random.default_rng(6)
    kernel = MerlinFidelityKernel(**ZZ_LAYOUT, trainable_mesh=True)
    features = rng.uniform(0, 2 * np.pi, (3, 2))
    theta = rng.uniform(-np.pi, np.pi, kernel.num_parameters)
    prepared = kernel.prepare(features)
    unitaries = _perceval_unitaries(kernel, prepared, theta)
    clicks = tuple(int(n > 0) for n in kernel.input_state)
    expected = kernel.matrix(prepared, theta)
    for i, j in product(range(3), repeat=2):
        distribution = _inversion_distribution(
            unitaries[i], unitaries[j], kernel.input_state
        )
        threshold_probability = sum(
            probability
            for outcome, probability in distribution.items()
            if tuple(int(n > 0) for n in outcome) == clicks
        )
        assert threshold_probability == pytest.approx(expected[i, j], abs=1e-10)


def test_phase_scale_is_applied_once():
    features = np.random.default_rng(7).uniform(0, 1, (4, 2))
    scaled = MerlinFidelityKernel(
        **{**ZZ_LAYOUT, "encoding_scale": 2.0}, trainable_mesh=False
    )
    unscaled = MerlinFidelityKernel(
        **{**ZZ_LAYOUT, "encoding_scale": 1.0}, trainable_mesh=False
    )
    np.testing.assert_allclose(
        scaled.matrix(scaled.prepare(features), np.zeros(0)),
        unscaled.matrix(unscaled.prepare(2.0 * features), np.zeros(0)),
        atol=1e-12,
    )


def test_fixed_mixers_do_not_depend_on_torch_global_seed():
    features = np.random.default_rng(8).uniform(0, 2 * np.pi, (4, 2))
    matrices = []
    for torch_seed in (0, 123):
        torch.manual_seed(torch_seed)
        kernel = MerlinFidelityKernel(**ZZ_LAYOUT, trainable_mesh=True)
        matrices.append(kernel.matrix(kernel.prepare(features), np.full(12, 0.3)))
    np.testing.assert_array_equal(matrices[0], matrices[1])


def test_layout_parameters_and_validation():
    kernel = MerlinFidelityKernel(**COSET_LAYOUT, trainable_mesh=True)
    assert kernel.input_state == [1, 0, 1, 0, 1, 0, 1]
    assert kernel.num_parameters == 7 * 6
    assert kernel.fock_dimension == 210
    states = kernel.states(kernel.prepare(np.zeros((3, 14))), np.zeros(42))
    np.testing.assert_allclose(np.sum(np.abs(states) ** 2, axis=1), 1.0, atol=1e-12)
    assert (
        MerlinFidelityKernel(**COSET_LAYOUT, trainable_mesh=False).num_parameters == 0
    )
    with pytest.raises(ValueError):
        kernel.states(kernel.prepare(np.zeros((1, 14))), np.zeros(5))
    with pytest.raises(ValueError):
        alternating_input_state(4, 3)
    with pytest.raises(ValueError):
        MerlinFidelityKernel(**{**ZZ_LAYOUT, "mixer_seeds": [1]}, trainable_mesh=True)


def _merlin_config(**overrides):
    cfg = load_runtime_ready_config()
    cfg["data_root"] = str(REPO_ROOT / "data")
    named = json.loads((PROJECT_DIR / "configs" / "zz_spsa_merlin.json").read_text())
    cfg = deep_update(deepcopy(cfg), named)
    return deep_update(cfg, overrides)


def test_runner_uses_merlin_kernel(tmp_path):
    from lib.runner import train_and_evaluate

    cfg = _merlin_config(
        training={"optimizer_options": {"maxiter": 3}, "subkernel_size": 8},
        evaluation={"trajectory_eval_every": 0},
    )
    metrics = train_and_evaluate(cfg, tmp_path)
    kernel = metrics["kernel"]
    assert kernel["backend"] == "merlin"
    assert kernel["ansatz"] == "mesh"
    assert kernel["num_parameters"] == 12
    assert kernel["num_photons"] == 2 and kernel["num_modes"] == 4
    assert kernel["input_state"] == [1, 0, 1, 0]
    assert kernel["encoding"]["scale"] == 2.0
    assert metrics["training"]["evaluations_total"] == 9
    assert np.load(tmp_path / "trajectory.npz")["thetas"].shape == (3, 12)
    assert set(metrics["evaluation"]) == {
        "trained_at_stop",
        "untrained",
        "final_iterate",
        "feature_map_only",
    }
    assert (
        json.loads((tmp_path / "run_status.json").read_text())["status"] == "COMPLETED"
    )


def test_runner_rejects_gate_ansatz_on_merlin_backend(tmp_path):
    from lib.runner import train_and_evaluate

    cfg = _merlin_config(kernel={"ansatz": "HE"})
    with pytest.raises(ValueError, match="mesh"):
        train_and_evaluate(cfg, tmp_path)
