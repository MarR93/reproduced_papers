"""The vectorised simulator must reproduce Qiskit statevectors exactly."""

from __future__ import annotations

import numpy as np
import pytest
from lib.circuits import (
    COSET_ENTANGLER_MAP,
    Ansatz,
    CovariantFeatureMap,
    FidelityKernel,
    IQPFeatureMap,
    ZZFeatureMap,
)
from qiskit import QuantumCircuit
from qiskit.circuit.library import efficient_su2, real_amplitudes, zz_feature_map
from qiskit.quantum_info import Statevector


def qiskit_ansatz(name: str, num_qubits: int, reps: int) -> QuantumCircuit:
    if name == "HE":
        return efficient_su2(num_qubits, reps=reps)
    return real_amplitudes(num_qubits, reps=reps)


def bind(circuit: QuantumCircuit, values: np.ndarray) -> QuantumCircuit:
    return circuit.assign_parameters(dict(zip(circuit.parameters, values)))


def qiskit_covariant(features: np.ndarray, num_qubits: int) -> QuantumCircuit:
    circuit = QuantumCircuit(num_qubits)
    for source, target in COSET_ENTANGLER_MAP:
        circuit.cz(source, target)
    for qubit in range(num_qubits):
        circuit.rz(-2 * features[2 * qubit + 1], qubit)
        circuit.rx(-2 * features[2 * qubit], qubit)
    return circuit


def qiskit_iqp(
    features: np.ndarray, num_qubits: int, bandwidth: float
) -> QuantumCircuit:
    def u_z(circuit: QuantumCircuit) -> None:
        # exp(i a Z) = RZ(-2a); exp(i b Z_j Z_l) = RZZ(-2b)
        for j in range(num_qubits):
            circuit.rz(-2 * bandwidth * features[j], j)
        for j in range(num_qubits):
            for k in range(j + 1, num_qubits):
                circuit.rzz(-2 * bandwidth**2 * features[j] * features[k], j, k)

    circuit = QuantumCircuit(num_qubits)
    circuit.h(range(num_qubits))
    u_z(circuit)
    circuit.h(range(num_qubits))
    u_z(circuit)
    return circuit


def assert_same_state(ours: np.ndarray, reference: np.ndarray) -> None:
    # Gate decompositions may differ by a global phase only.
    overlap = np.vdot(reference, ours)
    assert abs(abs(overlap) - 1.0) < 1e-10
    np.testing.assert_allclose(
        ours * np.conj(overlap) / abs(overlap), reference, atol=1e-10
    )


@pytest.mark.parametrize("name", ["HE", "RA"])
@pytest.mark.parametrize("num_qubits", [2, 3, 7])
def test_ansatz_matches_qiskit(name, num_qubits):
    rng = np.random.default_rng(1)
    reference_circuit = qiskit_ansatz(name, num_qubits, reps=3)
    ansatz = Ansatz(name, num_qubits, reps=3)
    assert ansatz.num_parameters == reference_circuit.num_parameters
    theta = rng.uniform(-np.pi, np.pi, ansatz.num_parameters)
    reference = Statevector(bind(reference_circuit, theta)).data
    assert_same_state(ansatz.state(theta), reference)


def test_zz_feature_map_matches_qiskit_after_ansatz():
    rng = np.random.default_rng(2)
    ansatz = Ansatz("HE", 2, reps=3)
    theta = rng.uniform(-np.pi, np.pi, ansatz.num_parameters)
    feature_map = ZZFeatureMap(2, reps=2)
    features = rng.uniform(0, 2 * np.pi, (4, 2))
    ours = feature_map.apply(feature_map.prepare(features), ansatz.state(theta))
    for row, x in zip(ours, features):
        circuit = bind(qiskit_ansatz("HE", 2, 3), theta)
        circuit.compose(bind(zz_feature_map(2, reps=2), x), inplace=True)
        assert_same_state(row, Statevector(circuit).data)


def test_covariant_feature_map_matches_qiskit_after_ansatz():
    rng = np.random.default_rng(3)
    ansatz = Ansatz("RA", 7, reps=3)
    theta = rng.uniform(-np.pi, np.pi, ansatz.num_parameters)
    feature_map = CovariantFeatureMap(7)
    features = rng.normal(size=(3, 14))
    ours = feature_map.apply(feature_map.prepare(features), ansatz.state(theta))
    for row, x in zip(ours, features):
        circuit = bind(qiskit_ansatz("RA", 7, 3), theta)
        circuit.compose(qiskit_covariant(x, 7), inplace=True)
        assert_same_state(row, Statevector(circuit).data)


def test_iqp_feature_map_matches_qiskit_after_ansatz():
    rng = np.random.default_rng(4)
    num_qubits = 4
    ansatz = Ansatz("HE", num_qubits, reps=3)
    theta = rng.uniform(-np.pi, np.pi, ansatz.num_parameters)
    feature_map = IQPFeatureMap(num_qubits, bandwidth=2.0 / num_qubits)
    features = rng.normal(size=(3, num_qubits))
    ours = feature_map.apply(feature_map.prepare(features), ansatz.state(theta))
    for row, x in zip(ours, features):
        circuit = bind(qiskit_ansatz("HE", num_qubits, 3), theta)
        circuit.compose(qiskit_iqp(x, num_qubits, 2.0 / num_qubits), inplace=True)
        assert_same_state(row, Statevector(circuit).data)


def test_kernel_matrix_is_fidelity_matrix():
    rng = np.random.default_rng(5)
    kernel = FidelityKernel(ZZFeatureMap(2, reps=2), Ansatz("RA", 2, reps=3))
    theta = rng.uniform(-np.pi, np.pi, kernel.num_parameters)
    rows = kernel.prepare(rng.uniform(0, 2 * np.pi, (5, 2)))
    columns = kernel.prepare(rng.uniform(0, 2 * np.pi, (3, 2)))
    square = kernel.matrix(rows, theta)
    np.testing.assert_allclose(square, square.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(square), 1.0)
    assert np.all((square >= -1e-12) & (square <= 1 + 1e-12))
    rectangular = kernel.matrix(rows, theta, columns)
    states_rows = kernel.states(rows, theta)
    states_columns = kernel.states(columns, theta)
    expected = np.abs(states_rows.conj() @ states_columns.T) ** 2
    np.testing.assert_allclose(rectangular, expected, atol=1e-12)
