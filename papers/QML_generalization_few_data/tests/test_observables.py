"""Phase 5 classical baseline: features, classifier and a tiny run."""

from __future__ import annotations

import copy
import json
from functools import reduce

import numpy as np
import pytest
import torch
from common import build_project_cli_parser, load_runtime_ready_config
from lib.hamiltonian import ground_state
from lib.observables_classical import (
    FEATURE_NAMES,
    ObservableClassifier,
    n_parameters,
    observable_features,
    pauli_expectation,
)

PAULI = {
    "I": np.eye(2),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]]),
    "Y": np.array([[0.0, -1j], [1j, 0.0]]),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]]),
}


def _dense_expectation(state: np.ndarray, n_qubits: int, pauli: dict) -> float:
    # Qubit 0 is the most significant tensor factor (big-endian, as lib.data).
    operator = reduce(
        np.kron, [PAULI[pauli.get(qubit, "I")] for qubit in range(n_qubits)]
    )
    return float(np.real(state.conj() @ operator @ state))


@pytest.mark.parametrize(
    "pauli",
    [
        {0: "Z"},
        {2: "X", 3: "X"},
        {5: "X", 0: "Z", 1: "X"},
        {1: "X", 2: "Y", 3: "Z", 4: "Y", 5: "X"},
        {0: "Z", 1: "Z", 2: "Z"},
    ],
)
def test_pauli_expectation_matches_dense_operator(pauli):
    rng = np.random.default_rng(3)
    states = rng.normal(size=(3, 2**6))
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    fast = pauli_expectation(torch.from_numpy(states), 6, pauli)
    dense = [_dense_expectation(state, 6, pauli) for state in states]
    assert np.allclose(fast.numpy(), dense, atol=1e-12)


def test_odd_y_string_is_rejected():
    with pytest.raises(ValueError, match="Odd number of Y"):
        pauli_expectation(torch.ones(1, 2**6, dtype=torch.float64), 6, {0: "Y"})


def _features(j1: float, j2: float, n_qubits: int = 8) -> dict[str, float]:
    state, _, _ = ground_state(n_qubits, j1, j2, compute_gap=False)
    values = observable_features(
        torch.from_numpy(state)[None],
        n_qubits,
        estimation="exact",
        shots=1,
        generator=torch.Generator().manual_seed(0),
    )[0]
    return dict(zip(FEATURE_NAMES, values.tolist()))


def test_order_parameters_identify_the_phases():
    spt = _features(0.0, 3.0)
    trivial = _features(0.0, 0.0)
    ferro = _features(3.0, 0.0)
    antiferro = _features(-3.0, 0.0)
    # The string equals the stabilizer product up to a sign ((-1) at n = 8).
    assert abs(spt["SPT_string"]) > 0.5 > abs(trivial["SPT_string"])
    assert abs(trivial["Z_string"]) > 0.9 > abs(spt["Z_string"])
    # r = 4 sites apart: ferro > 0, antiferro (-1)^r > 0 too, but nearest XX differs.
    assert ferro["XX_half_chain"] > 0.5 and abs(antiferro["XX_half_chain"]) > 0.5
    assert ferro["XX_nearest"] > 0.5 and antiferro["XX_nearest"] < -0.5


def test_shot_features_are_seeded_and_close_to_exact():
    state, _, _ = ground_state(8, 1.0, 2.0, compute_gap=False)
    states = torch.from_numpy(state)[None]

    def estimate(seed: int) -> torch.Tensor:
        return observable_features(
            states,
            8,
            estimation="shots",
            shots=8192,
            generator=torch.Generator().manual_seed(seed),
        )

    exact = observable_features(
        states, 8, estimation="exact", shots=1, generator=torch.Generator()
    )
    assert torch.equal(estimate(4), estimate(4))
    assert not torch.equal(estimate(4), estimate(5))
    assert torch.allclose(estimate(4), exact, atol=0.03)
    with pytest.raises(ValueError, match="Unknown feature_estimation"):
        observable_features(
            states, 8, estimation="noisy", shots=1, generator=torch.Generator()
        )


@pytest.mark.parametrize(
    ("classifier", "hidden", "expected"),
    [("logistic", 7, 28), ("mlp", 7, 81), ("mlp", 9, 103)],
)
def test_classifier_parameter_counts_and_gradients(classifier, hidden, expected):
    model = ObservableClassifier(classifier, hidden, seed=2)
    assert n_parameters(model) == expected
    logits = model(torch.rand(5, len(FEATURE_NAMES), dtype=torch.float64))
    assert logits.shape == (5, 4)
    (logits.sum() + model.weight_penalty()).backward()
    assert all(parameter.grad is not None for parameter in model.parameters())
    same = ObservableClassifier(classifier, hidden, seed=2)
    other = ObservableClassifier(classifier, hidden, seed=3)
    first = torch.cat([p.flatten() for p in model.parameters()])
    assert torch.equal(first, torch.cat([p.flatten() for p in same.parameters()]))
    assert not torch.equal(first, torch.cat([p.flatten() for p in other.parameters()]))
    with pytest.raises(ValueError, match="Unknown classifier"):
        ObservableClassifier("svm", hidden, seed=0)


def test_cli_flags_reach_the_config():
    parser, _ = build_project_cli_parser()
    args = parser.parse_args(
        ["--classifier", "logistic", "--hidden", "9", "--l2", "0.1"]
        + ["--feature-estimation", "shots"]
    )
    assert args.classifier == "logistic" and args.hidden == 9
    assert args.l2 == pytest.approx(0.1) and args.feature_estimation == "shots"


def test_tiny_observable_baseline_run_writes_evidence(tmp_path):
    from lib import runner

    cfg = copy.deepcopy(load_runtime_ready_config())
    cfg["experiment"]["name"] = "observable_baseline"
    cfg["data"].update(
        n_qubits=6, n_train=6, n_validation=5, n_test=8, eval_batch_size=4
    )
    cfg["model"] = {"backend": "classical", "classifier": "mlp", "hidden": 7, "l2": 0.0}
    cfg["training"] = {"optimizer": "adam", "iterations": 5, "learning_rate": 0.01}
    cfg["evaluation"] = {"feature_estimation": "exact", "feature_shots": 8192}
    run_dir = tmp_path / "run_test"
    run_dir.mkdir()
    (run_dir / "config_snapshot.json").write_text(json.dumps({"stub": True}))
    runner.train_and_evaluate(cfg, run_dir)
    status = json.loads((run_dir / "run_status.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert status["status"] == "COMPLETED"
    assert metrics["n_parameters"] == 81 and metrics["backend"] == "classical"
    assert len(metrics["train_features"]) == 6
    assert sum(map(sum, metrics["final"]["test_confusion"])) == 8
    assert (run_dir / "model.pt").is_file()
