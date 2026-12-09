import numpy as np
import pytest
from lib.summary import decompose_loss_gap


def test_decomposition_is_exact_on_the_sample():
    rng = np.random.default_rng(0)
    losses = rng.uniform(0, 0.2, 500)
    distances = rng.uniform(0, 2, 500)
    parts = decompose_loss_gap(losses, distances, train_loss=0.01, train_margin=0.5)
    retained = distances >= 0.5
    retained_fraction = retained.mean()
    shift = (1 - retained_fraction) * (
        losses[~retained].mean() - losses[retained].mean()
    )
    assert parts["reported"] == pytest.approx(losses.mean() - 0.01)
    assert parts["shift"] == pytest.approx(shift)
    assert parts["in_distribution"] + parts["shift"] == pytest.approx(parts["reported"])
    assert parts["retained"] == retained.sum() and parts["total"] == 500


def test_zero_margin_has_no_shift():
    losses = np.array([0.1, 0.2, 0.3])
    parts = decompose_loss_gap(losses, np.array([0.0, 0.1, 2.0]), 0.05, 0.0)
    assert parts["shift"] == 0.0
    assert parts["retained"] == 3


def test_rejects_empty_retained_set():
    with pytest.raises(ValueError):
        decompose_loss_gap(np.array([0.1]), np.array([0.1]), 0.0, 0.5)


def _synthetic_scores(seeds=(0, 1, 2), n_test=200):
    rng = np.random.default_rng(1)
    distances = rng.uniform(0, 2, n_test)
    rows = [
        (n, n_train, seed) for n in (8, 12) for n_train in (5, 30) for seed in seeds
    ]
    losses = np.stack(
        [
            rng.uniform(0, 0.2, n_test) + 0.05 / n_train + 0.01 * (n == 12)
            for n, n_train, _ in rows
        ]
    )
    return {
        "sweep": np.array("synthetic_20260101-000000"),
        "n_qubits": np.array([row[0] for row in rows]),
        "n_train": np.array([row[1] for row in rows]),
        "seed": np.array([row[2] for row in rows]),
        "margin": np.full(len(rows), 0.5),
        "train_loss": np.full(len(rows), 0.01),
        "mismatch": np.zeros(len(rows)),
        "losses": losses,
        "distances": np.tile(distances, (len(rows), 1)),
    }


def test_summary_cells_and_paired_contrasts_are_consistent():
    from utils.gap_decomposition import summarize_sweep

    summary = summarize_sweep(_synthetic_scores())
    cells = {(cell["n_qubits"], cell["n_train"]): cell for cell in summary["cells"]}
    assert len(cells) == 4 and summary["runs"] == 12
    for cell in cells.values():
        assert cell["gap_in_distribution"] + cell["shift"] == pytest.approx(
            cell["gap_reported"]
        )
        low, high = cell["gap_in_distribution_ci95"]
        assert low <= high
    contrasts = [c for c in summary["contrasts"] if c["gap"] == "in_distribution"]
    assert {c["n_train"] for c in contrasts} == {5, 30}
    for contrast in contrasts:
        first, second = contrast["n_qubits_pair"]
        expected = (
            cells[(first, contrast["n_train"])]["gap_in_distribution"]
            - cells[(second, contrast["n_train"])]["gap_in_distribution"]
        )
        assert contrast["difference"] == pytest.approx(expected)
