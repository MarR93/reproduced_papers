"""Training and evaluation loops for the two experiments.

QCNN (``qcnn_phase``): the paper optimizes Eq. (12) with SPSA and growing shot
counts. Primary optimizer here: Adam on the exact loss through autograd (same
forward map and loss, different derivative estimator and no shot noise during
training, documented in LOG.md). ``spsa`` is available as the paper-family
control. Parameters are saved at every checkpoint so the test set, which may
be large, is generated and scored once for all checkpoints (paper Fig. 2b
plots test accuracy against training accuracy along the optimization).

Compiling (``compile``): qFactor-style sweeps or Adam, see
:mod:`lib.compiling`.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .compiling import (
    OBJECTIVES,
    HermitianGenerators,
    apply_circuit,
    mean_infidelity,
    qfactor_sweep,
)
from .qcnn import QCNN, label_probability_loss, predict_exact, predict_from_shots
from .statevector import (
    to_flat_state,
    to_tensor_state,
    unitary_channel_diamond_distance,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], None]


def parameter_vector(model: nn.Module) -> torch.Tensor:
    """Copy of all trainable parameters of ``model`` as one flat tensor.

    Both QCNN models (:class:`lib.qcnn.QCNN`, one ``(T, 15)`` angle tensor;
    :class:`lib.qcnn_merlin.PhotonicQCNN`, several MerLin phase tensors) are
    checkpointed, perturbed (SPSA) and restored through this flat view, in
    ``model.parameters()`` order.
    """
    return torch.cat(
        [parameter.detach().reshape(-1) for parameter in model.parameters()]
    ).clone()


def load_parameter_vector(model: nn.Module, vector: torch.Tensor) -> None:
    """Write a flat vector from :func:`parameter_vector` back in place."""
    total = sum(parameter.numel() for parameter in model.parameters())
    if vector.numel() != total:
        raise ValueError(
            f"Parameter vector has {vector.numel()} entries, expected {total}"
        )
    offset = 0
    with torch.no_grad():
        for parameter in model.parameters():
            size = parameter.numel()
            parameter.copy_(vector[offset : offset + size].view_as(parameter))
            offset += size


def _qcnn_probabilities(
    model: nn.Module, states: torch.Tensor, micro_batch: int
) -> torch.Tensor:
    """Forward pass in micro-batches to bound memory at large ``n``."""
    return torch.cat(
        [
            model(states[start : start + micro_batch])
            for start in range(0, len(states), micro_batch)
        ]
    )


def _qcnn_loss_and_accuracy(
    model: nn.Module, states: torch.Tensor, labels: torch.Tensor, micro_batch: int
) -> tuple[float, float]:
    with torch.no_grad():
        probabilities = _qcnn_probabilities(model, states, micro_batch)
    loss = float(label_probability_loss(probabilities, labels))
    accuracy = float((predict_exact(probabilities) == labels).double().mean())
    return loss, accuracy


def train_qcnn(
    model: nn.Module,
    train_loader: DataLoader,
    training_cfg: dict,
    *,
    generator: torch.Generator,
    report_progress: ProgressCallback,
) -> dict:
    """Optimize the QCNN on the training split.

    Required keys in ``training_cfg``: ``optimizer`` (``adam`` or ``spsa``),
    ``iterations``, ``checkpoint_every``, ``micro_batch``, and either
    ``learning_rate`` (Adam) or ``spsa`` gains ``a``, ``c``, ``A``, ``alpha``,
    ``gamma``.

    Returns
    -------
    dict
        ``history`` (per-iteration training loss), ``checkpoints`` (iteration,
        training loss and accuracy, and the angle tensor at that point) and
        the initial angles.
    """
    states, labels, *_ = next(iter(train_loader))
    labels = labels.long()
    micro_batch = int(training_cfg["micro_batch"])
    iterations = int(training_cfg["iterations"])
    checkpoint_every = int(training_cfg["checkpoint_every"])
    optimizer_name = training_cfg["optimizer"]
    initial_angles = parameter_vector(model)

    def full_loss() -> torch.Tensor:
        total = torch.zeros((), dtype=torch.float64)
        for start in range(0, len(states), micro_batch):
            chunk = slice(start, start + micro_batch)
            probabilities = model(states[chunk])
            weight = probabilities.shape[0] / len(states)
            total = total + weight * label_probability_loss(
                probabilities, labels[chunk]
            )
        return total

    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(), lr=float(training_cfg["learning_rate"])
        )
    elif optimizer_name == "spsa":
        spsa = training_cfg["spsa"]
    else:
        raise ValueError(
            f"Unknown QCNN optimizer {optimizer_name!r}; expected 'adam' or 'spsa'"
        )

    history: list[float] = []
    checkpoints: list[dict] = []

    def record_checkpoint(iteration: int) -> None:
        loss, accuracy = _qcnn_loss_and_accuracy(model, states, labels, micro_batch)
        checkpoints.append(
            {
                "iteration": iteration,
                "train_loss": loss,
                "train_accuracy": accuracy,
                "angles": parameter_vector(model),
            }
        )
        logger.info(
            "CHECKPOINT_SAVED | iteration=%d | train_loss=%.6f | train_accuracy=%.4f",
            iteration,
            loss,
            accuracy,
        )

    logger.info(
        "TRAINING_STARTED | model=qcnn | optimizer=%s | iterations=%d | n_train=%d | "
        "blocks=%d | max_reuse=%d",
        optimizer_name,
        iterations,
        len(states),
        model.n_blocks,
        model.max_reuse,
    )
    record_checkpoint(0)
    for iteration in range(1, iterations + 1):
        if optimizer_name == "adam":
            optimizer.zero_grad()
            loss = full_loss()
            loss.backward()
            optimizer.step()
            loss_value = float(loss.detach())
        else:
            gain_a = spsa["a"] / (iteration + spsa["A"]) ** spsa["alpha"]
            gain_c = spsa["c"] / iteration ** spsa["gamma"]
            direction = (
                torch.randint(
                    0, 2, initial_angles.shape, generator=generator, dtype=torch.float64
                )
                * 2
                - 1
            )
            with torch.no_grad():
                base = parameter_vector(model)
                load_parameter_vector(model, base + gain_c * direction)
                loss_plus = float(full_loss())
                load_parameter_vector(model, base - gain_c * direction)
                loss_minus = float(full_loss())
                gradient = (loss_plus - loss_minus) / (2 * gain_c) * direction
                load_parameter_vector(model, base - gain_a * gradient)
            loss_value = 0.5 * (loss_plus + loss_minus)
        history.append(loss_value)
        logger.info(
            "TRAIN_ITERATION_COMPLETED | iteration=%d/%d | loss=%.8f",
            iteration,
            iterations,
            loss_value,
        )
        if iteration % checkpoint_every == 0 or iteration == iterations:
            record_checkpoint(iteration)
        report_progress(iteration, iterations, "iterations")
    return {
        "history": history,
        "checkpoints": checkpoints,
        "initial_angles": initial_angles,
    }


def evaluate_qcnn_checkpoints(
    model: nn.Module,
    loader: DataLoader,
    checkpoints: list[dict],
    *,
    split: str,
    shots: int,
    micro_batch: int,
    generator: torch.Generator,
) -> tuple[list[dict], dict[str, list]]:
    """Score every checkpoint on one split in a single pass over the data.

    Returns
    -------
    records : list of dict
        One record per checkpoint with the exact-probability accuracy, the
        ``shots``-sample accuracy (paper: 8192 shots, least frequent outcome),
        the mean loss and the confusion counts of the exact predictions.
    final_predictions : dict of list
        Per-point ``j1``, ``j2``, ``label``, ``predicted`` and
        ``predicted_shots`` (``None`` without shots) of the last checkpoint
        (paper Fig. 2a map of misclassified points).
    """
    logger.info(
        "EVALUATION_STARTED | split=%s | checkpoints=%d | shots=%d",
        split,
        len(checkpoints),
        shots,
    )
    totals = [
        {
            "loss_sum": 0.0,
            "correct_exact": 0,
            "correct_shots": 0,
            "per_phase": np.zeros((4, 4), dtype=int),
        }
        for _ in checkpoints
    ]
    count = 0
    small_gaps = 0
    final_predictions: dict[str, list] = {
        "j1": [],
        "j2": [],
        "label": [],
        "predicted": [],
        "predicted_shots": [],
    }
    last_index = len(checkpoints) - 1
    original = parameter_vector(model)
    with torch.no_grad():
        for states, labels, j1, j2, gaps in loader:
            labels = labels.long()
            count += len(labels)
            small_gaps += int(
                (gaps < 1e-8).sum()
            )  # nan gaps (not computed) never count
            for index, (record, checkpoint) in enumerate(zip(totals, checkpoints)):
                load_parameter_vector(model, checkpoint["angles"])
                probabilities = _qcnn_probabilities(model, states, micro_batch)
                predictions = predict_exact(probabilities)
                record["loss_sum"] += float(
                    label_probability_loss(probabilities, labels)
                ) * len(labels)
                record["correct_exact"] += int((predictions == labels).sum())
                shot_predictions = None
                if shots > 0:
                    shot_predictions = predict_from_shots(
                        probabilities, shots, generator
                    )
                    record["correct_shots"] += int((shot_predictions == labels).sum())
                if index == last_index:
                    final_predictions["j1"].extend(j1.tolist())
                    final_predictions["j2"].extend(j2.tolist())
                    final_predictions["label"].extend(labels.tolist())
                    final_predictions["predicted"].extend(predictions.tolist())
                    final_predictions["predicted_shots"].extend(
                        shot_predictions.tolist()
                        if shot_predictions is not None
                        else [None] * len(labels)
                    )
                for truth, guess in zip(labels.tolist(), predictions.tolist()):
                    record["per_phase"][truth, guess] += 1
            logger.debug("EVALUATION_CHUNK | split=%s | seen=%d", split, count)
        load_parameter_vector(model, original)
    results = []
    for record, checkpoint in zip(totals, checkpoints):
        results.append(
            {
                "iteration": checkpoint["iteration"],
                f"{split}_loss": record["loss_sum"] / count,
                f"{split}_accuracy": record["correct_exact"] / count,
                f"{split}_accuracy_shots": (record["correct_shots"] / count)
                if shots > 0
                else None,
                f"{split}_confusion": record["per_phase"].tolist(),
            }
        )
    final = results[-1]
    logger.info(
        "EVALUATION_COMPLETED | split=%s | size=%d | final_accuracy=%.4f | "
        "final_accuracy_shots=%s | final_loss=%.6f | gaps_below_1e-8=%d",
        split,
        count,
        final[f"{split}_accuracy"],
        final[f"{split}_accuracy_shots"],
        final[f"{split}_loss"],
        small_gaps,
    )
    return results, final_predictions


def qcnn_gate_changes(
    model: QCNN, initial_angles: torch.Tensor, final_angles: torch.Tensor
) -> list[float]:
    """Diamond distance of each trainable block from its initialization.

    ``initial_angles`` and ``final_angles`` are flat :func:`parameter_vector`
    copies of the qubit QCNN's ``(T, 15)`` angles.
    """
    from .qcnn import ANGLES_PER_BLOCK, two_qubit_block

    initial_angles = initial_angles.view(-1, ANGLES_PER_BLOCK)
    final_angles = final_angles.view(-1, ANGLES_PER_BLOCK)
    return [
        unitary_channel_diamond_distance(two_qubit_block(start), two_qubit_block(end))
        for start, end in zip(initial_angles, final_angles)
    ]


def train_compiler(
    initial_gate_sets: list[list[torch.Tensor]],
    layout: list[tuple[int, int]],
    train_inputs: torch.Tensor,
    train_targets: torch.Tensor,
    test_inputs: torch.Tensor,
    test_targets: torch.Tensor,
    training_cfg: dict,
    *,
    report_progress: ProgressCallback,
) -> dict:
    """Optimize the compiling circuit from one or more initializations.

    The fixed-layout ansatz has local optima (Phase 2 finding, LOG.md), so a
    run may use several random restarts; the restart with the lowest final
    **training** loss is kept (no test information is used for selection).

    Required keys in ``training_cfg``: ``optimizer`` (``qfactor`` or
    ``adam``), ``objective`` (``phase_blind`` or ``phase_sensitive``, see
    :mod:`lib.compiling`), ``max_iterations`` (per restart),
    ``train_objective_tolerance`` (stop a restart once the training **objective**
    is below it), ``record_every`` (iterations between trajectory points with
    the training and test infidelity; the first and last iterations are
    always recorded) and ``learning_rate`` for Adam. Restart selection also
    uses the training objective.

    Returns
    -------
    dict
        ``trajectory`` of the selected restart (iteration, training
        objective, training and test infidelity), its initial and final
        gates, the selected restart index and every restart's final training
        objective.
    """
    optimizer_name = training_cfg["optimizer"]
    if optimizer_name not in ("qfactor", "adam"):
        raise ValueError(
            f"Unknown compiler optimizer {optimizer_name!r}; expected 'qfactor' or 'adam'"
        )
    objective_name = training_cfg["objective"]
    if objective_name not in OBJECTIVES:
        raise ValueError(
            f"Unknown compiler objective {objective_name!r}; expected {sorted(OBJECTIVES)}"
        )
    objective = OBJECTIVES[objective_name]
    max_iterations = int(training_cfg["max_iterations"])
    record_every = int(training_cfg["record_every"])
    tolerance = float(training_cfg["train_objective_tolerance"])
    n_qubits = int(round(math.log2(train_inputs.shape[1])))
    total_iterations = max_iterations * len(initial_gate_sets)

    logger.info(
        "TRAINING_STARTED | model=compiler | optimizer=%s | objective=%s | restarts=%d | "
        "max_iterations_per_restart=%d | n_train=%d | n_gates=%d | n_qubits=%d",
        optimizer_name,
        objective_name,
        len(initial_gate_sets),
        max_iterations,
        train_inputs.shape[0],
        len(layout),
        n_qubits,
    )
    restarts = []
    for restart, initial_gates in enumerate(initial_gate_sets):
        trajectory = []

        def record(
            restart: int,
            iteration: int,
            gates: list[torch.Tensor],
            trajectory: list[dict],
            train_objective: float,
        ) -> None:
            train_loss = mean_infidelity(train_inputs, train_targets, gates, layout)
            test_loss = mean_infidelity(test_inputs, test_targets, gates, layout)
            trajectory.append(
                {
                    "iteration": iteration,
                    "train_objective": train_objective,
                    "train_loss": train_loss,
                    "test_loss": test_loss,
                }
            )
            logger.info(
                "TRAJECTORY_RECORDED | restart=%d | iteration=%d | "
                "train_objective=%.3e | train_loss=%.3e | test_loss=%.3e",
                restart,
                iteration,
                train_objective,
                train_loss,
                test_loss,
            )

        gates = [gate.clone() for gate in initial_gates]
        record(
            restart,
            0,
            gates,
            trajectory,
            objective(train_inputs, train_targets, gates, layout),
        )
        if optimizer_name == "adam":
            generators = HermitianGenerators(gates)
            optimizer = torch.optim.Adam(
                generators.parameters(), lr=float(training_cfg["learning_rate"])
            )
        stop_reason = "max_iterations"
        for iteration in range(1, max_iterations + 1):
            if optimizer_name == "qfactor":
                with torch.no_grad():
                    gates = qfactor_sweep(
                        train_inputs,
                        train_targets,
                        gates,
                        layout,
                        objective=objective_name,
                    )
            else:
                optimizer.zero_grad()
                current = generators.gates()
                outputs = to_flat_state(
                    apply_circuit(
                        to_tensor_state(train_inputs, n_qubits), current, layout
                    )
                )
                overlaps = (train_targets.conj() * outputs).sum(dim=1)
                if objective_name == "phase_blind":
                    loss = 1.0 - (overlaps.abs() ** 2).mean()
                else:
                    loss = 1.0 - overlaps.mean().abs() ** 2
                loss.backward()
                optimizer.step()
                gates = [gate.detach() for gate in generators.gates()]
            train_objective = objective(train_inputs, train_targets, gates, layout)
            logger.info(
                "TRAIN_ITERATION_COMPLETED | restart=%d | iteration=%d/%d | "
                "train_objective=%.3e",
                restart,
                iteration,
                max_iterations,
                train_objective,
            )
            report_progress(
                restart * max_iterations + iteration, total_iterations, "iterations"
            )
            finished = train_objective < tolerance or iteration == max_iterations
            if iteration % record_every == 0 or finished:
                record(restart, iteration, gates, trajectory, train_objective)
            if train_objective < tolerance:
                stop_reason = "train_objective_tolerance"
                break
        logger.info(
            "RESTART_FINISHED | restart=%d | reason=%s | iterations=%d | "
            "train_objective=%.3e | train_loss=%.3e",
            restart,
            stop_reason,
            trajectory[-1]["iteration"],
            trajectory[-1]["train_objective"],
            trajectory[-1]["train_loss"],
        )
        restarts.append(
            {
                "trajectory": trajectory,
                "initial_gates": initial_gates,
                "gates": gates,
                "stop_reason": stop_reason,
            }
        )
        if stop_reason == "train_objective_tolerance":
            break
    final_losses = [entry["trajectory"][-1]["train_objective"] for entry in restarts]
    selected = int(np.argmin(final_losses))
    logger.info(
        "RESTART_SELECTED | restart=%d | rule=lowest_final_train_objective | "
        "final_train_objectives=%s",
        selected,
        [f"{value:.3e}" for value in final_losses],
    )
    return {
        **restarts[selected],
        "selected_restart": selected,
        "restart_final_train_objectives": final_losses,
    }
