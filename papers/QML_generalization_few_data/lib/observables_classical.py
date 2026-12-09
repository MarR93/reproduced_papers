"""Classical local-observable learner: the Phase 5 fair baseline for CC1.

This is an independent control, not part of the paper (which reports no
baseline). A classical model receives a fixed vector of few-body expectation
values of each ground state and learns the 4 phases from the same ``N``
training points as the QCNN (see ``LOG.md``, "Phase 5 Comparison Plan").

Features (site averages over the periodic chain, ``r = n // 2``; qubit ``q``
is bit ``n - 1 - q`` of the basis index, big-endian as in :mod:`lib.data`):

====  ============================================================
f1    ``<Z_j>``                                  (field term)
f2    ``<X_j X_{j+1}>``                          (``J1`` term)
f3    ``<X_{j-1} Z_j X_{j+1}>``                  (``J2`` cluster term)
f4    ``<X_j X_{j+r}>``                          (long-range order)
f5    ``<X_j Y_{j+1} Z_{j+2..j+r-2} Y_{j+r-1} X_{j+r}>`` (SPT string,
      product of the cluster stabilizers ``X Z X`` up to a sign)
f6    ``<Z_j ... Z_{j+r-1}>``                    (trivial-phase string)
====  ============================================================
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
from torch import nn

logger = logging.getLogger(__name__)

FEATURE_NAMES = (
    "Z",
    "XX_nearest",
    "XZX",
    "XX_half_chain",
    "SPT_string",
    "Z_string",
)
N_CLASSES = 4
CLASSIFIERS = ("logistic", "mlp")
FEATURE_ESTIMATIONS = ("exact", "shots")


def _string_operators(n_qubits: int, site: int) -> list[dict[int, str]]:
    """The six Pauli strings of :data:`FEATURE_NAMES` anchored at ``site``."""
    if n_qubits < 6 or n_qubits % 2:
        raise ValueError(f"Features need an even n_qubits >= 6, got {n_qubits}")
    half = n_qubits // 2

    def wrap(offset: int) -> int:
        return (site + offset) % n_qubits

    spt = {wrap(0): "X", wrap(1): "Y", wrap(half - 1): "Y", wrap(half): "X"}
    spt.update({wrap(offset): "Z" for offset in range(2, half - 1)})
    return [
        {wrap(0): "Z"},
        {wrap(0): "X", wrap(1): "X"},
        {wrap(-1): "X", wrap(0): "Z", wrap(1): "X"},
        {wrap(0): "X", wrap(half): "X"},
        spt,
        {wrap(offset): "Z" for offset in range(half)},
    ]


def pauli_expectation(
    states: torch.Tensor, n_qubits: int, pauli: dict[int, str]
) -> torch.Tensor:
    """Exact ``<psi|P|psi>`` for a batch of real states ``(batch, 2**n)``.

    ``P |b> = i^{n_Y} (-1)^{|b & (Y|Z mask)|} |b xor (X|Y mask)>``, so the
    expectation is a signed overlap of ``psi`` with its bit-flipped copy.
    Strings with an odd number of ``Y`` have zero expectation on real
    states and are rejected.
    """
    if torch.is_complex(states):
        raise ValueError("pauli_expectation expects real states")
    flip_mask = sign_mask = 0
    n_y = 0
    for qubit, letter in pauli.items():
        bit = 1 << (n_qubits - 1 - qubit)
        if letter in ("X", "Y"):
            flip_mask |= bit
        if letter in ("Y", "Z"):
            sign_mask |= bit
        if letter == "Y":
            n_y += 1
        elif letter not in ("X", "Z"):
            raise ValueError(f"Unknown Pauli letter {letter!r}")
    if n_y % 2:
        raise ValueError("Odd number of Y: expectation is imaginary")
    index = torch.arange(2**n_qubits)
    masked = index & sign_mask
    parity = torch.zeros_like(index)
    for bit_position in range(n_qubits):
        parity ^= (masked >> bit_position) & 1
    sign = (1 - 2 * parity).to(states.dtype) * (-1) ** (n_y // 2)
    return (states[:, index ^ flip_mask] * states * sign).sum(dim=1)


def site_expectations(states: torch.Tensor, n_qubits: int) -> torch.Tensor:
    """Per-site expectations ``(batch, 6, n_qubits)`` of the six strings."""
    per_site = [
        torch.stack(
            [
                pauli_expectation(states, n_qubits, pauli)
                for pauli in _string_operators(n_qubits, site)
            ],
            dim=1,
        )
        for site in range(n_qubits)
    ]
    return torch.stack(per_site, dim=2)


def observable_features(
    states: torch.Tensor,
    n_qubits: int,
    *,
    estimation: str,
    shots: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Site-averaged features ``(batch, 6)``, exact or shot-estimated.

    With ``estimation = "shots"`` every per-site expectation ``e`` is replaced
    by ``2 k / shots - 1`` with ``k ~ Binomial(shots, (1 + e) / 2)`` (one
    measurement setting per string and site) before averaging.
    """
    if estimation not in FEATURE_ESTIMATIONS:
        raise ValueError(
            f"Unknown feature_estimation {estimation!r}; expected {FEATURE_ESTIMATIONS}"
        )
    expectations = site_expectations(states, n_qubits)
    if estimation == "shots":
        probability = ((1 + expectations) / 2).clamp(0.0, 1.0)
        counts = torch.binomial(
            torch.full_like(probability, float(shots)), probability, generator=generator
        )
        expectations = 2 * counts / shots - 1
    return expectations.mean(dim=2)


class ObservableClassifier(nn.Module):
    """Logistic regression or one-hidden-layer tanh MLP on the 6 features.

    Parameters
    ----------
    classifier : str
        ``"logistic"`` (``6 -> 4``, 28 parameters) or ``"mlp"``
        (``6 -> hidden -> 4``, ``11 * hidden + 4`` parameters).
    hidden : int
        Hidden width of the MLP; ignored for ``"logistic"``.
    seed : int
        Seed of the PyTorch default initialization.
    """

    def __init__(self, classifier: str, hidden: int, seed: int) -> None:
        super().__init__()
        if classifier not in CLASSIFIERS:
            raise ValueError(
                f"Unknown classifier {classifier!r}; expected {CLASSIFIERS}"
            )
        self.classifier = classifier
        n_features = len(FEATURE_NAMES)
        with torch.random.fork_rng():
            torch.manual_seed(int(seed))
            if classifier == "logistic":
                self.network = nn.Linear(n_features, N_CLASSES)
            else:
                self.network = nn.Sequential(
                    nn.Linear(n_features, int(hidden)),
                    nn.Tanh(),
                    nn.Linear(int(hidden), N_CLASSES),
                )
        self.network.double()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Class logits ``(batch, 4)``."""
        return self.network(features)

    def weight_penalty(self) -> torch.Tensor:
        """``sum ||W||^2`` over weight matrices (biases not penalized)."""
        return sum(
            (module.weight**2).sum()
            for module in self.network.modules()
            if isinstance(module, nn.Linear)
        )


def n_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return int(sum(parameter.numel() for parameter in model.parameters()))


def train_classifier(
    model: ObservableClassifier,
    features: torch.Tensor,
    labels: torch.Tensor,
    training_cfg: dict,
    l2: float,
    *,
    report_progress: Callable[[int, int, str], None],
) -> list[dict]:
    """Full-batch Adam on cross-entropy + ``l2 * sum ||W||^2``.

    Returns the loss history (every iteration). The final iterate is used
    (no checkpoint selection), as for the QCNN.
    """
    if training_cfg["optimizer"] != "adam":
        raise ValueError("The observable baseline is trained with Adam only")
    iterations = int(training_cfg["iterations"])
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(training_cfg["learning_rate"])
    )
    loss_function = nn.CrossEntropyLoss()
    logger.info(
        "TRAINING_STARTED | model=%s | optimizer=adam | iterations=%d | n_train=%d | "
        "l2=%g | lr=%g | parameters=%d",
        model.classifier,
        iterations,
        len(labels),
        l2,
        float(training_cfg["learning_rate"]),
        n_parameters(model),
    )
    history = []
    for iteration in range(1, iterations + 1):
        optimizer.zero_grad()
        cross_entropy = loss_function(model(features), labels)
        objective = cross_entropy + l2 * model.weight_penalty()
        objective.backward()
        optimizer.step()
        history.append(
            {"iteration": iteration, "cross_entropy": float(cross_entropy.detach())}
        )
        logger.info(
            "TRAIN_ITERATION_COMPLETED | iteration=%d/%d | cross_entropy=%.6f | objective=%.6f",
            iteration,
            iterations,
            float(cross_entropy.detach()),
            float(objective.detach()),
        )
        if iteration % 50 == 0 or iteration == iterations:
            report_progress(iteration, iterations, "iterations")
    return history


def evaluate_classifier(
    model: ObservableClassifier, features: torch.Tensor, labels: torch.Tensor
) -> dict:
    """Accuracy, cross-entropy, predictions and confusion matrix of one split."""
    with torch.no_grad():
        logits = model(features)
        predictions = logits.argmax(dim=1)
        cross_entropy = float(nn.functional.cross_entropy(logits, labels))
    confusion = torch.zeros(N_CLASSES, N_CLASSES, dtype=torch.long)
    for true, predicted in zip(labels.tolist(), predictions.tolist()):
        confusion[true, predicted] += 1
    return {
        "accuracy": float((predictions == labels).double().mean()),
        "cross_entropy": cross_entropy,
        "predictions": predictions.tolist(),
        "confusion": confusion.tolist(),
    }
