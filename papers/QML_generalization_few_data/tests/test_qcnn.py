"""QCNN structure and gradient checks."""

from __future__ import annotations

import math

import pytest
import torch
from lib.qcnn import QCNN, label_probability_loss, qcnn_schedule, two_qubit_block
from lib.statevector import unitary_channel_diamond_distance


def test_block_is_unitary():
    block = two_qubit_block(torch.rand(15, dtype=torch.float64) * 6)
    assert torch.allclose(
        block.conj().T @ block, torch.eye(4, dtype=torch.complex128), atol=1e-12
    )


def test_schedule_matches_reference_code_at_n8():
    layers, kinds, readout = qcnn_schedule(8)
    assert kinds == ["conv", "pool", "conv", "pool", "conv"]
    assert layers[0] == [(0, 1), (2, 3), (4, 5), (6, 7), (1, 2), (3, 4), (5, 6), (7, 0)]
    assert layers[1] == [(0, 1), (2, 3), (4, 5), (6, 7)]
    assert layers[2] == [(1, 3), (5, 7), (3, 5), (7, 1)]
    assert layers[3] == [(1, 3), (5, 7)]
    assert layers[4] == [(3, 7)]
    assert readout == (3, 7)


@pytest.mark.parametrize("n_qubits,expected_blocks", [(8, 5), (12, 7), (16, 7)])
def test_shared_block_count_is_logarithmic(n_qubits, expected_blocks):
    model = QCNN(n_qubits, share_gates=True, generator=torch.Generator().manual_seed(0))
    assert model.n_blocks == expected_blocks
    assert model.max_reuse <= n_qubits


def test_probabilities_normalized_and_gradient_finite():
    model = QCNN(8, share_gates=True, generator=torch.Generator().manual_seed(1))
    states = torch.randn(3, 256, dtype=torch.float64)
    states = states / states.norm(dim=1, keepdim=True)
    probabilities = model(states)
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(3, dtype=torch.float64))
    loss = label_probability_loss(probabilities, torch.tensor([0, 1, 3]))
    loss.backward()
    assert torch.isfinite(model.angles.grad).all() and model.angles.grad.abs().sum() > 0


def test_unshared_model_has_one_block_per_position():
    model = QCNN(8, share_gates=False, generator=torch.Generator().manual_seed(0))
    assert model.n_blocks == 8 + 4 + 4 + 2 + 1 and model.max_reuse == 1


def test_diamond_distance_values():
    identity = torch.eye(2, dtype=torch.complex128)
    pauli_x = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
    assert unitary_channel_diamond_distance(identity, identity) == pytest.approx(
        0.0, abs=1e-12
    )
    assert unitary_channel_diamond_distance(identity, 1j * identity) == pytest.approx(
        0.0, abs=1e-12
    )
    assert unitary_channel_diamond_distance(identity, pauli_x) == pytest.approx(2.0)
    small = torch.diag(
        torch.tensor([1, complex(math.cos(0.2), math.sin(0.2))], dtype=torch.complex128)
    )
    assert unitary_channel_diamond_distance(identity, small) == pytest.approx(
        2 * math.sin(0.1), abs=1e-12
    )


def test_autograd_matches_finite_differences():
    """Backprop through the statevector equals the central finite difference."""
    model = QCNN(8, share_gates=True, generator=torch.Generator().manual_seed(2))
    states = torch.randn(2, 256, dtype=torch.float64)
    states = states / states.norm(dim=1, keepdim=True)
    labels = torch.tensor([2, 0])
    loss = label_probability_loss(model(states), labels)
    loss.backward()
    analytic = model.angles.grad[1, 4].item()
    step = 1e-6
    with torch.no_grad():
        model.angles[1, 4] += step
        plus = label_probability_loss(model(states), labels).item()
        model.angles[1, 4] -= 2 * step
        minus = label_probability_loss(model(states), labels).item()
    assert analytic == pytest.approx((plus - minus) / (2 * step), abs=1e-7)


def test_spsa_training_runs_and_logs(tmp_path):
    import numpy as np
    from lib.data import ClusterPhaseDataset
    from lib.training import train_qcnn
    from torch.utils.data import DataLoader

    dataset = ClusterPhaseDataset(
        8,
        np.array([0.0, 3.0, -3.0]),
        np.array([3.0, 0.0, 0.0]),
        precompute=True,
        compute_gap=False,
    )
    loader = DataLoader(dataset, batch_size=3)
    model = QCNN(8, share_gates=True, generator=torch.Generator().manual_seed(0))
    result = train_qcnn(
        model,
        loader,
        {
            "optimizer": "spsa",
            "iterations": 4,
            "checkpoint_every": 2,
            "micro_batch": 8,
            "spsa": {"a": 0.6, "c": 0.2, "A": 10, "alpha": 0.602, "gamma": 0.101},
        },
        generator=torch.Generator().manual_seed(0),
        report_progress=lambda *_: None,
    )
    assert len(result["history"]) == 4
    assert [checkpoint["iteration"] for checkpoint in result["checkpoints"]] == [
        0,
        2,
        4,
    ]
