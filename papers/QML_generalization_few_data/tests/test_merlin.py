"""Phase 4 photonic adaptation: MerLin QCNN and photonic compiling analog."""

from __future__ import annotations

import copy
import itertools
import json
import math

import pytest
import torch
from common import load_runtime_ready_config
from lib.compiling_merlin import (
    Interferometer,
    get_phases,
    initial_student_phases,
    phase_optimal_frobenius,
    set_phases,
    training_inputs,
    two_photon_dimension,
)
from lib.qcnn_merlin import PhotonicQCNN, flat_states_to_images
from lib.training import load_parameter_vector, parameter_vector


def _random_states(count: int, n_qubits: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    states = torch.randn(count, 2**n_qubits, generator=generator, dtype=torch.float64)
    return states / states.norm(dim=1, keepdim=True)


@pytest.mark.parametrize("conv_pool_stages", [0, 1])
def test_photonic_qcnn_outputs_four_probabilities_with_gradients(conv_pool_stages):
    model = PhotonicQCNN(
        6, conv_pool_stages=conv_pool_stages, generator=torch.Generator().manual_seed(0)
    )
    probabilities = model(_random_states(5, 6))
    assert probabilities.shape == (5, 4)
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(5, dtype=torch.float64))
    assert (probabilities >= -1e-12).all()
    probabilities[:, 0].mean().backward()
    for parameter in model.parameters():
        assert parameter.requires_grad and parameter.grad is not None
        assert parameter.grad.abs().sum() > 0
    expected_phases = {0: 120, 1: 32}[conv_pool_stages]
    assert model.n_blocks == expected_phases


def test_photonic_qcnn_is_seeded_and_round_trips_parameters():
    states = _random_states(3, 6)
    first = PhotonicQCNN(
        6, conv_pool_stages=0, generator=torch.Generator().manual_seed(4)
    )
    second = PhotonicQCNN(
        6, conv_pool_stages=0, generator=torch.Generator().manual_seed(4)
    )
    assert torch.equal(parameter_vector(first), parameter_vector(second))
    reference = first(states)
    saved = parameter_vector(first)
    load_parameter_vector(first, torch.zeros_like(saved))
    assert not torch.allclose(first(states), reference)
    load_parameter_vector(first, saved)
    assert torch.allclose(first(states), reference)


def test_flat_states_map_first_half_qubits_to_rows():
    n_qubits = 4
    index = 0b1001  # qubits (big-endian) 1,0 | 0,1 -> row 2, column 1
    state = torch.zeros(1, 2**n_qubits, dtype=torch.float64)
    state[0, index] = 1.0
    image = flat_states_to_images(state, n_qubits)
    assert image.shape == (1, 1, 4, 4)
    assert image[0, 0, 2, 1] == 1.0 and image.sum() == 1.0


def test_photonic_qcnn_rejects_odd_qubits_and_too_many_levels():
    generator = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError, match="even"):
        PhotonicQCNN(5, conv_pool_stages=0, generator=generator)
    with pytest.raises(ValueError, match="incompatible"):
        PhotonicQCNN(6, conv_pool_stages=4, generator=generator)


def _permanent_amplitude(unitary, input_occupation, output_occupation):
    rows = [mode for mode, count in enumerate(output_occupation) for _ in range(count)]
    cols = [mode for mode, count in enumerate(input_occupation) for _ in range(count)]
    sub = unitary[rows][:, cols]
    permanent = sum(
        math.prod(sub[i, order[i]] for i in range(len(rows)))
        for order in itertools.permutations(range(len(rows)))
    )
    norm = math.prod(math.factorial(c) for c in input_occupation) * math.prod(
        math.factorial(c) for c in output_occupation
    )
    return permanent / math.sqrt(norm)


def test_interferometer_two_photon_amplitudes_match_permanents():
    from merlin.core import EncodingSpace, StateVector

    n_modes = 3
    dimension = two_photon_dimension(n_modes)
    model = Interferometer(n_modes, 2)
    unitary = model.one_photon_unitary()
    assert torch.allclose(
        unitary.conj().T @ unitary, torch.eye(n_modes, dtype=unitary.dtype), atol=1e-10
    )
    basis = StateVector.from_tensor(
        torch.eye(dimension, dtype=torch.complex128),
        encoding=EncodingSpace.FOCK,
        n_modes=n_modes,
        n_photons=2,
    )
    keys = [tuple(basis.basis[k]) for k in range(dimension)]
    outputs = model(torch.eye(dimension, dtype=torch.complex128))
    expected = torch.tensor(
        [[_permanent_amplitude(unitary, i, o) for o in keys] for i in keys],
        dtype=torch.complex128,
    )
    assert torch.allclose(outputs, expected, atol=1e-10)
    assert model.n_phases == n_modes**2


def test_phase_optimal_frobenius_ignores_global_phase_only():
    model = Interferometer(3, 2)
    unitary = model.one_photon_unitary()
    assert phase_optimal_frobenius(unitary * complex(0, 1), unitary) < 1e-12
    shifted = unitary.clone()
    shifted[:, 0] *= complex(0, 1)
    assert phase_optimal_frobenius(shifted, unitary) > 0.1


def test_training_inputs_and_near_teacher_initialization():
    generator = torch.Generator().manual_seed(0)
    basis = training_inputs("fock_basis", 4, 10, generator)
    assert torch.equal(basis.abs().sum(dim=1), torch.ones(4, dtype=torch.float64))
    assert len({int(row.abs().argmax()) for row in basis}) == 4
    with pytest.raises(ValueError, match="Only 10"):
        training_inputs("fock_basis", 11, 10, generator)
    with pytest.raises(ValueError, match="Unknown train_distribution"):
        training_inputs("computational_basis", 2, 10, generator)
    teacher = torch.linspace(0, 1, 9, dtype=torch.float64)
    same = initial_student_phases(teacher, "near_teacher", 0.0, generator)
    assert torch.equal(same, teacher)
    model = Interferometer(3, 2)
    set_phases(model, teacher)
    assert torch.equal(get_phases(model), teacher)


def _run(cfg, tmp_path):
    from lib import runner

    run_dir = tmp_path / "run_test"
    run_dir.mkdir()
    (run_dir / "config_snapshot.json").write_text(json.dumps({"stub": True}))
    runner.train_and_evaluate(cfg, run_dir)
    status = json.loads((run_dir / "run_status.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    return status, metrics


def test_tiny_merlin_qcnn_run_writes_evidence(tmp_path):
    cfg = copy.deepcopy(load_runtime_ready_config())
    cfg["data"].update(
        n_qubits=6, n_train=4, n_validation=5, n_test=6, eval_batch_size=6
    )
    cfg["model"].update(backend="merlin", conv_pool_stages=0)
    cfg["training"].update(iterations=3, checkpoint_every=2, micro_batch=100)
    cfg["evaluation"]["shots"] = 64
    status, metrics = _run(cfg, tmp_path)
    assert status["status"] == "COMPLETED"
    assert metrics["backend"] == "merlin"
    assert metrics["photonic_setup"]["photons"] == 2
    assert metrics["photonic_setup"]["modes"] == 16
    assert len(metrics["phase_changes"]) == metrics["n_angles"] == 120
    assert [point["iteration"] for point in metrics["checkpoint_curve"]] == [0, 2, 3]


def test_unknown_qcnn_backend_fails_clearly(tmp_path):
    cfg = copy.deepcopy(load_runtime_ready_config())
    cfg["model"]["backend"] = "photonic"
    with pytest.raises(ValueError, match="Unknown QCNN backend"):
        _run(cfg, tmp_path)


def test_tiny_photonic_compile_run_writes_evidence(tmp_path):
    cfg = copy.deepcopy(load_runtime_ready_config())
    cfg["experiment"]["name"] = "photonic_compile"
    cfg["data"] = {
        "n_modes": 3,
        "n_photons": 2,
        "n_train": 2,
        "train_distribution": "haar",
        "n_test": 4,
        "test_seed": 5,
        "target_seed": 7,
    }
    cfg["model"] = {
        "backend": "merlin",
        "initialization": "near_teacher",
        "perturbation_epsilon": 0.1,
    }
    cfg["training"] = {
        "optimizer": "adam",
        "learning_rate": 0.01,
        "max_iterations": 6,
        "train_objective_tolerance": 1e-14,
        "record_every": 2,
    }
    cfg["evaluation"] = {"success_frobenius_threshold": 1e-5}
    status, metrics = _run(cfg, tmp_path)
    assert status["status"] == "COMPLETED"
    assert metrics["n_phases_T"] == 9 and metrics["fock_dimension"] == 6
    assert [p["iteration"] for p in metrics["trajectory"]] == [2, 4, 6]
    assert metrics["trajectory"][-1]["train_objective"] < 1
    assert metrics["final"]["success"] in (True, False)
