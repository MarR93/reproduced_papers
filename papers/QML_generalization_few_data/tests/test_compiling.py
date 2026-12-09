"""Compiling checks: exact QFT decomposition, qFactor monotonicity, perturbation size."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from lib.compiling import (
    build_layout,
    frobenius_distance_to_qft,
    haar_unitary,
    mean_infidelity,
    perturb_gate,
    qfactor_sweep,
    qft_layout,
    textbook_qft_gates,
)
from lib.data import compiling_input_states, qft_apply


@pytest.mark.parametrize("n_qubits", [2, 3, 4, 6])
def test_textbook_gates_compile_qft_exactly(n_qubits):
    layout = qft_layout(n_qubits)
    gates = textbook_qft_gates(n_qubits)
    assert len(gates) == len(layout) == n_qubits * (n_qubits - 1) // 2 + n_qubits // 2
    assert frobenius_distance_to_qft(gates, layout, n_qubits) == pytest.approx(
        0.0, abs=1e-9
    )


def test_brickwall_has_same_gate_count():
    assert len(build_layout("brickwall", 5)) == len(build_layout("qft", 5))


def test_perturbation_has_requested_spectral_distance():
    rng = np.random.default_rng(0)
    gate = haar_unitary(rng)
    perturbed = perturb_gate(gate, 0.1, rng)
    assert torch.allclose(
        perturbed.conj().T @ perturbed, torch.eye(4, dtype=torch.complex128), atol=1e-12
    )
    assert float(torch.linalg.matrix_norm(gate - perturbed, ord=2)) == pytest.approx(
        0.1, abs=1e-10
    )


def _overlap_sum(inputs, targets, gates, layout):
    from lib.compiling import apply_circuit
    from lib.statevector import to_flat_state, to_tensor_state

    outputs = to_flat_state(apply_circuit(to_tensor_state(inputs, 3), gates, layout))
    return float((targets.conj() * outputs).sum(dim=1).abs().sum())


def test_qfactor_sweeps_never_decrease_the_overlap_objective():
    rng = np.random.default_rng(1)
    layout = qft_layout(3)
    inputs = compiling_input_states(rng, "haar", 3, 4)
    targets = qft_apply(inputs)
    gates = [haar_unitary(rng) for _ in layout]
    objective = [_overlap_sum(inputs, targets, gates, layout)]
    for _ in range(30):
        gates = qfactor_sweep(inputs, targets, gates, layout, objective="phase_blind")
        objective.append(_overlap_sum(inputs, targets, gates, layout))
    assert all(
        later >= earlier - 1e-10 for earlier, later in zip(objective, objective[1:])
    )
    for gate in gates:
        assert torch.allclose(
            gate.conj().T @ gate, torch.eye(4, dtype=torch.complex128), atol=1e-10
        )


def test_qfactor_recovers_qft_from_near_solution():
    rng = np.random.default_rng(3)
    layout = qft_layout(4)
    inputs = compiling_input_states(rng, "haar", 4, 3)
    targets = qft_apply(inputs)
    gates = [perturb_gate(gate, 0.1, rng) for gate in textbook_qft_gates(4)]
    # qFactor sweeps converge linearly here (~1e-7 after 100, ~3e-10 after 1000).
    for _ in range(1000):
        gates = qfactor_sweep(inputs, targets, gates, layout, objective="phase_blind")
    assert mean_infidelity(inputs, targets, gates, layout) < 1e-8
    assert frobenius_distance_to_qft(gates, layout, 4) < 1e-5


def test_qfactor_ignores_per_state_output_phases():
    rng = np.random.default_rng(2)
    layout = qft_layout(3)
    inputs = compiling_input_states(rng, "haar", 3, 3)
    targets = qft_apply(inputs)
    phases = torch.exp(
        1j * torch.tensor([0.3, 1.7, -2.2], dtype=torch.float64)
    ).unsqueeze(1)
    gates = [haar_unitary(np.random.default_rng(5)) for _ in layout]
    first = qfactor_sweep(inputs, targets, gates, layout, objective="phase_blind")
    second = qfactor_sweep(
        inputs, targets * phases, gates, layout, objective="phase_blind"
    )
    for gate_a, gate_b in zip(first, second):
        assert torch.allclose(gate_a, gate_b, atol=1e-10)
    assert math.isfinite(mean_infidelity(inputs, targets, first, layout))


def test_phase_sensitive_objective_sees_relative_phases_of_basis_inputs():
    # U D with D diagonal fits every computational-basis pair under the
    # phase-blind risk but not under the summed-overlap objective.
    from lib.compiling import summed_overlap_infidelity

    rng = np.random.default_rng(4)
    layout = qft_layout(3)
    inputs = compiling_input_states(rng, "computational_basis", 3, 4)
    targets = qft_apply(inputs)
    gates = textbook_qft_gates(3)
    diagonal = torch.diag(
        torch.exp(1j * torch.tensor([0.0, 0.9, -1.3, 2.0], dtype=torch.float64))
    )
    first_a, first_b = layout[0]
    assert first_a < first_b
    # Prepend a diagonal gate on the first slot's qubits (diagonal commutes
    # with basis inputs up to phases).
    shifted = [gates[0] @ diagonal, *gates[1:]]
    assert mean_infidelity(inputs, targets, shifted, layout) < 1e-12
    assert summed_overlap_infidelity(inputs, targets, shifted, layout) > 1e-3
    assert summed_overlap_infidelity(inputs, targets, gates, layout) < 1e-12


def test_phase_sensitive_qfactor_recovers_qft_from_basis_inputs_near_solution():
    from lib.compiling import summed_overlap_infidelity

    rng = np.random.default_rng(6)
    layout = qft_layout(3)
    inputs = compiling_input_states(rng, "computational_basis", 3, 8)
    targets = qft_apply(inputs)
    gates = [perturb_gate(gate, 0.1, rng) for gate in textbook_qft_gates(3)]
    for _ in range(300):
        gates = qfactor_sweep(
            inputs, targets, gates, layout, objective="phase_sensitive"
        )
    assert summed_overlap_infidelity(inputs, targets, gates, layout) < 1e-8
    assert frobenius_distance_to_qft(gates, layout, 3) < 1e-5
