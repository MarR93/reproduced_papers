"""Runtime entry point: one run = one training of one model.

Experiments (``cfg["experiment"]["name"]``):

- ``qcnn_phase``: QCNN phase recognition on cluster-model ground states for
  one ``(n_qubits, n_train, seed)`` (paper Fig. 2). Sweeps over ``N``, ``n``
  and seeds are launched as separate runs. ``model.backend`` selects the
  paper's qubit QCNN (``qubit``, :mod:`lib.qcnn`) or the Phase 4 photonic
  adaptation (``merlin``, :mod:`lib.qcnn_merlin`).
- ``compile``: variational QFT compiling for one ``(n_qubits, n_train,
  distribution, seed)`` (paper Figs. 3 and 4).
- ``photonic_compile``: Phase 4 photonic analog of compiling: an ``m``-mode
  MerLin interferometer learned from ``N`` two-photon state pairs
  (:mod:`lib.compiling_merlin`).
- ``observable_baseline``: Phase 5 classical baseline: logistic regression or
  a small MLP on site-averaged few-body expectation values of the same
  ground states (:mod:`lib.observables_classical`); writes ``model.pt``
  instead of checkpoints.

Artifacts written to ``run_dir`` besides the runtime's ``run.log`` and
``config_snapshot.json``:

- ``run_status.json``: structured state under the experiment-logging contract;
- ``metrics.json``: final metrics, per-checkpoint (QCNN) or per-iteration
  (compiler) curves, and per-gate changes ``Delta_t`` (Theorem 3);
- ``checkpoints.pt`` (QCNN): flat trainable-parameter vector at every
  checkpoint (qubit QCNN: the ``(T, 15)`` angles flattened);
- ``final_gates.pt`` (compiler): trained ``4 x 4`` gates and the layout.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from .compiling import (
    build_layout,
    frobenius_distance_to_qft,
    gate_changes,
    haar_unitary,
    perturb_gate,
    textbook_qft_gates,
)
from .compiling_merlin import (
    Interferometer,
    get_phases,
    initial_student_phases,
    phase_optimal_frobenius,
    seeded_generator,
    set_phases,
    teacher_phases,
    train_interferometer,
    training_inputs,
    two_photon_dimension,
    wrapped_phase_changes,
)
from .compiling_merlin import (
    haar_states as photonic_haar_states,
)
from .data import build_dataloader, split_rng
from .experiment_logging import git_state, sha256, utc_now, write_json
from .observables_classical import (
    FEATURE_NAMES,
    ObservableClassifier,
    evaluate_classifier,
    n_parameters,
    observable_features,
    train_classifier,
)
from .qcnn import QCNN
from .qcnn_merlin import PhotonicQCNN, phase_changes
from .training import (
    evaluate_qcnn_checkpoints,
    qcnn_gate_changes,
    train_compiler,
    train_qcnn,
)

logger = logging.getLogger(__name__)

STATUS_SCHEMA_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[3]


def _write_predictions_csv(path: Path, predictions: dict[str, list]) -> None:
    """Final-checkpoint test predictions, one row per test point."""
    columns = list(predictions)
    rows = zip(*(predictions[column] for column in columns))
    with path.open("w", encoding="utf-8") as handle:
        handle.write(",".join(columns) + "\n")
        for row in rows:
            handle.write(
                ",".join("" if value is None else repr(value) for value in row) + "\n"
            )


def _run_qcnn_phase(cfg: dict, run_dir: Path, status: dict, report_progress) -> dict:
    data_cfg, model_cfg, training_cfg = cfg["data"], cfg["model"], cfg["training"]
    evaluation_cfg = cfg["evaluation"]
    status["dataset"] = {
        "name": "generalized_cluster_ground_states (synthetic, paper Eq. 11)",
        "splits": {
            "train": {"size": data_cfg["n_train"], "seed": cfg["seed"]},
            "validation": {
                "size": data_cfg["n_validation"],
                "seed": data_cfg["validation_seed"],
            },
            "test": {"size": data_cfg["n_test"], "seed": data_cfg["test_seed"]},
        },
        "preprocessing": "exact sparse ground state, periodic chain, real float64, big-endian",
        "subset": f"n_qubits={data_cfg['n_qubits']}, boundary_margin={data_cfg['boundary_margin']}",
    }
    status["selection"] = {
        "name": "test_accuracy",
        "direction": "maximize",
        "split": "test",
        "checkpoint": "final iteration (no selection on test)",
    }
    write_json(run_dir / "run_status.json", status)

    train_loader = build_dataloader(cfg, "train")
    validation_loader = build_dataloader(cfg, "validation")
    test_loader = build_dataloader(cfg, "test")
    train_dataset = train_loader.dataset
    logger.info(
        "DATASET_READY | train=%d | validation=%d | test=%d | train_class_counts=%s",
        len(train_dataset),
        len(validation_loader.dataset),
        len(test_loader.dataset),
        train_dataset.class_counts(),
    )

    generator = torch.Generator().manual_seed(int(cfg["seed"]))
    backend = model_cfg["backend"]
    if backend == "qubit":
        model = QCNN(
            int(data_cfg["n_qubits"]),
            share_gates=bool(model_cfg["share_gates"]),
            generator=generator,
        )
    elif backend == "merlin":
        model = PhotonicQCNN(
            int(data_cfg["n_qubits"]),
            conv_pool_stages=int(model_cfg["conv_pool_stages"]),
            generator=generator,
        )
        logger.info(
            "PHOTONIC_MODEL | photons=2 | modes=%d | dense_modes=%d | "
            "dense_outcomes=%d | computation_space=FOCK | detector=pnr | "
            "trainable_phases=%d | max_window_reuse=%d",
            2 * model.side,
            model.dense_modes,
            model.dense_outcomes,
            model.n_blocks,
            model.max_reuse,
        )
    else:
        raise ValueError(
            f"Unknown QCNN backend {backend!r}; expected 'qubit' or 'merlin'"
        )
    trained = train_qcnn(
        model,
        train_loader,
        training_cfg,
        generator=generator,
        report_progress=report_progress,
    )
    checkpoints = trained["checkpoints"]
    torch.save(
        {
            "iterations": [checkpoint["iteration"] for checkpoint in checkpoints],
            "angles": torch.stack([checkpoint["angles"] for checkpoint in checkpoints]),
            "initial_angles": trained["initial_angles"],
        },
        run_dir / "checkpoints.pt",
    )
    logger.info("ARTIFACT_WRITTEN | path=checkpoints.pt")

    micro_batch = int(training_cfg["micro_batch"])
    shots = int(evaluation_cfg["shots"])
    shot_generator = torch.Generator().manual_seed(int(cfg["seed"]) + 1)
    final_only = [checkpoints[-1]]
    validation, _ = evaluate_qcnn_checkpoints(
        model,
        validation_loader,
        final_only,
        split="validation",
        shots=shots,
        micro_batch=micro_batch,
        generator=shot_generator,
    )
    test, test_predictions = evaluate_qcnn_checkpoints(
        model,
        test_loader,
        checkpoints,
        split="test",
        shots=shots,
        micro_batch=micro_batch,
        generator=shot_generator,
    )
    _write_predictions_csv(run_dir / "test_predictions.csv", test_predictions)
    logger.info("ARTIFACT_WRITTEN | path=test_predictions.csv")
    curve = [
        {
            "iteration": checkpoint["iteration"],
            "train_loss": checkpoint["train_loss"],
            "train_accuracy": checkpoint["train_accuracy"],
            **{key: value for key, value in record.items() if key != "test_confusion"},
        }
        for checkpoint, record in zip(checkpoints, test)
    ]
    final = curve[-1]
    if backend == "qubit":
        change_key = "gate_changes_diamond"
        changes = qcnn_gate_changes(
            model, trained["initial_angles"], checkpoints[-1]["angles"]
        )
        hardware = None
    else:
        change_key = "phase_changes"
        changes = phase_changes(trained["initial_angles"], checkpoints[-1]["angles"])
        hardware = {
            "computation_space": "FOCK",
            "detector": "photon-number resolving (MerLin QCNNClassifier default)",
            "photons": 2,
            "modes": 2 * model.side,
            "input_state": "ground state amplitudes loaded as a two-photon state "
            "(photon 1: mode = first n/2 qubits, photon 2: mode = last n/2 qubits)",
            "encoding": "amplitude (StateVector), real amplitudes",
            "conv_pool_stages": model.conv_pool_stages,
            "dense_modes": model.dense_modes,
            "dense_outcomes": model.dense_outcomes,
            "measurement": "QPool partial measurements + dense Fock probabilities "
            "grouped modulo 4 (ModGrouping) into the 4 phase outcomes",
            "postselection": "none",
            "simulator": f"MerLin {ml_version()} analytic CPU simulation",
        }
    return {
        "experiment": "qcnn_phase",
        "backend": backend,
        "photonic_setup": hardware,
        "n_qubits": int(data_cfg["n_qubits"]),
        "n_train": int(data_cfg["n_train"]),
        "seed": int(cfg["seed"]),
        "share_gates": bool(model_cfg["share_gates"]),
        "optimizer": training_cfg["optimizer"],
        "n_blocks_T": model.n_blocks,
        "max_reuse_M": model.max_reuse,
        "n_angles": int(sum(parameter.numel() for parameter in model.parameters())),
        "train_class_counts": train_dataset.class_counts(),
        "train_points": {
            "j1": train_dataset.j1.tolist(),
            "j2": train_dataset.j2.tolist(),
        },
        "final": {
            "train_loss": final["train_loss"],
            "train_accuracy": final["train_accuracy"],
            "test_loss": final["test_loss"],
            "test_accuracy": final["test_accuracy"],
            "test_accuracy_shots": final["test_accuracy_shots"],
            "validation_accuracy": validation[-1]["validation_accuracy"],
            "validation_loss": validation[-1]["validation_loss"],
            "generalization_gap_loss": final["test_loss"] - final["train_loss"],
            "generalization_gap_accuracy": final["train_accuracy"]
            - final["test_accuracy"],
            "test_confusion": test[-1]["test_confusion"],
        },
        "checkpoint_curve": curve,
        "train_loss_history": trained["history"],
        change_key: changes,
    }


def _split_features(
    loader, n_qubits: int, evaluation_cfg: dict, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Features and labels of one split, batch by batch."""
    features, labels = [], []
    for states, batch_labels, *_ in loader:
        features.append(
            observable_features(
                states.to(torch.float64),
                n_qubits,
                estimation=evaluation_cfg["feature_estimation"],
                shots=int(evaluation_cfg["feature_shots"]),
                generator=generator,
            )
        )
        labels.append(batch_labels.long())
    return torch.cat(features), torch.cat(labels)


def _run_observable_baseline(
    cfg: dict, run_dir: Path, status: dict, report_progress
) -> dict:
    data_cfg, model_cfg, training_cfg = cfg["data"], cfg["model"], cfg["training"]
    evaluation_cfg = cfg["evaluation"]
    n_qubits = int(data_cfg["n_qubits"])
    status["dataset"] = {
        "name": "generalized_cluster_ground_states (synthetic, paper Eq. 11)",
        "splits": {
            "train": {"size": data_cfg["n_train"], "seed": cfg["seed"]},
            "validation": {
                "size": data_cfg["n_validation"],
                "seed": data_cfg["validation_seed"],
            },
            "test": {"size": data_cfg["n_test"], "seed": data_cfg["test_seed"]},
        },
        "preprocessing": "exact sparse ground state, periodic chain; 6 site-averaged "
        f"Pauli-string expectations ({evaluation_cfg['feature_estimation']})",
        "subset": f"n_qubits={n_qubits}, boundary_margin={data_cfg['boundary_margin']}",
    }
    status["selection"] = {
        "name": "test_accuracy",
        "direction": "maximize",
        "split": "test",
        "checkpoint": "final iteration (no selection on test)",
    }
    write_json(run_dir / "run_status.json", status)

    feature_generator = torch.Generator().manual_seed(int(cfg["seed"]) + 7)
    features, labels = {}, {}
    for split in ("train", "validation", "test"):
        loader = build_dataloader(cfg, split)
        features[split], labels[split] = _split_features(
            loader, n_qubits, evaluation_cfg, feature_generator
        )
        logger.info(
            "FEATURES_READY | split=%s | size=%d | estimation=%s | class_counts=%s",
            split,
            len(labels[split]),
            evaluation_cfg["feature_estimation"],
            torch.bincount(labels[split], minlength=4).tolist(),
        )

    logger.info(
        "DATASET_READY | train=%d | validation=%d | test=%d | train_class_counts=%s",
        len(labels["train"]),
        len(labels["validation"]),
        len(labels["test"]),
        torch.bincount(labels["train"], minlength=4).tolist(),
    )
    model = ObservableClassifier(
        model_cfg["classifier"], int(model_cfg["hidden"]), int(cfg["seed"])
    )
    l2 = float(model_cfg["l2"])
    history = train_classifier(
        model,
        features["train"],
        labels["train"],
        training_cfg,
        l2,
        report_progress=report_progress,
    )
    torch.save(model.state_dict(), run_dir / "model.pt")
    logger.info("ARTIFACT_WRITTEN | path=model.pt")

    results = {}
    for split in ("train", "validation", "test"):
        logger.info("EVALUATION_STARTED | split=%s", split)
        results[split] = evaluate_classifier(model, features[split], labels[split])
        logger.info(
            "EVALUATION_COMPLETED | split=%s | size=%d | accuracy=%.4f | cross_entropy=%.6f",
            split,
            len(labels[split]),
            results[split]["accuracy"],
            results[split]["cross_entropy"],
        )
    train_dataset_points = features["train"].tolist()
    return {
        "experiment": "observable_baseline",
        "backend": "classical",
        "classifier": model.classifier,
        "hidden": int(model_cfg["hidden"]) if model.classifier == "mlp" else None,
        "l2": l2,
        "learning_rate": float(training_cfg["learning_rate"]),
        "n_parameters": n_parameters(model),
        "n_qubits": n_qubits,
        "n_train": int(data_cfg["n_train"]),
        "seed": int(cfg["seed"]),
        "feature_names": list(FEATURE_NAMES),
        "feature_estimation": evaluation_cfg["feature_estimation"],
        "feature_shots": int(evaluation_cfg["feature_shots"])
        if evaluation_cfg["feature_estimation"] == "shots"
        else None,
        "train_class_counts": torch.bincount(labels["train"], minlength=4).tolist(),
        "train_features": train_dataset_points,
        "final": {
            "train_accuracy": results["train"]["accuracy"],
            "validation_accuracy": results["validation"]["accuracy"],
            "test_accuracy": results["test"]["accuracy"],
            "train_cross_entropy": results["train"]["cross_entropy"],
            "validation_cross_entropy": results["validation"]["cross_entropy"],
            "test_cross_entropy": results["test"]["cross_entropy"],
            "generalization_gap_accuracy": results["train"]["accuracy"]
            - results["test"]["accuracy"],
            "test_confusion": results["test"]["confusion"],
        },
        "train_loss_history": history[:: max(1, len(history) // 100)] + history[-1:],
    }


def ml_version() -> str:
    """Installed MerLin distribution version (recorded with photonic results).

    Read from the package metadata: ``merlin.__version__`` reports 0.4.1 for
    the installed ``merlinquantum`` 0.4.2 distribution.
    """
    from importlib.metadata import version

    return version("merlinquantum")


def _initial_compiler_gates(cfg: dict, layout, rng: np.random.Generator):
    model_cfg = cfg["model"]
    initialization = model_cfg["initialization"]
    n_qubits = int(cfg["data"]["n_qubits"])
    if initialization == "random":
        return [haar_unitary(rng) for _ in layout]
    if initialization == "near_solution":
        if model_cfg["layout"] != "qft":
            raise ValueError("near_solution initialization needs the 'qft' layout")
        epsilon = float(model_cfg["perturbation_epsilon"])
        return [
            perturb_gate(gate, epsilon, rng) for gate in textbook_qft_gates(n_qubits)
        ]
    raise ValueError(
        f"Unknown initialization {initialization!r}; expected 'random' or 'near_solution'"
    )


def _run_compile(cfg: dict, run_dir: Path, status: dict, report_progress) -> dict:
    data_cfg, model_cfg, training_cfg = cfg["data"], cfg["model"], cfg["training"]
    n_qubits = int(data_cfg["n_qubits"])
    status["dataset"] = {
        "name": "qft_state_pairs (synthetic, paper Sec. II.C.2)",
        "splits": {
            "train": {
                "size": data_cfg["n_train"],
                "seed": cfg["seed"],
                "distribution": data_cfg["train_distribution"],
            },
            "test": {
                "size": data_cfg["n_test"],
                "seed": data_cfg["test_seed"],
                "distribution": data_cfg["test_distribution"],
            },
        },
        "preprocessing": "targets = U_QFT inputs (orthonormal inverse FFT), big-endian",
        "subset": f"n_qubits={n_qubits}",
    }
    status["selection"] = {
        "name": "frobenius_distance_to_qft",
        "direction": "minimize",
        "split": "train",
        "checkpoint": "last iteration (training stops at train_objective_tolerance)",
    }
    write_json(run_dir / "run_status.json", status)

    train_inputs, train_targets = next(iter(build_dataloader(cfg, "train")))
    test_inputs, test_targets = build_dataloader(cfg, "test").dataset.tensors
    logger.info(
        "DATASET_READY | train=%d | test=%d | dimension=%d",
        train_inputs.shape[0],
        test_inputs.shape[0],
        train_inputs.shape[1],
    )
    layout = build_layout(model_cfg["layout"], n_qubits)
    init_rng = split_rng(cfg["seed"], "train", "init")
    initial_gate_sets = [
        _initial_compiler_gates(cfg, layout, init_rng)
        for _ in range(int(training_cfg["restarts"]))
    ]
    trained = train_compiler(
        initial_gate_sets,
        layout,
        train_inputs,
        train_targets,
        test_inputs,
        test_targets,
        training_cfg,
        report_progress=report_progress,
    )
    final_gates = trained["gates"]
    torch.save(
        {"layout": layout, "gates": torch.stack(final_gates)},
        run_dir / "final_gates.pt",
    )
    logger.info("ARTIFACT_WRITTEN | path=final_gates.pt")

    logger.info("EVALUATION_STARTED | split=test | metric=infidelity,frobenius")
    frobenius = None
    if n_qubits <= int(cfg["evaluation"]["frobenius_max_qubits"]):
        frobenius = frobenius_distance_to_qft(final_gates, layout, n_qubits)
    success_threshold = float(cfg["evaluation"]["success_frobenius_threshold"])
    final = trained["trajectory"][-1]
    logger.info(
        "EVALUATION_COMPLETED | split=test | test_loss=%.3e | train_loss=%.3e | frobenius=%s",
        final["test_loss"],
        final["train_loss"],
        frobenius,
    )
    return {
        "experiment": "compile",
        "n_qubits": n_qubits,
        "n_train": int(data_cfg["n_train"]),
        "seed": int(cfg["seed"]),
        "train_distribution": data_cfg["train_distribution"],
        "layout": model_cfg["layout"],
        "initialization": model_cfg["initialization"],
        "optimizer": training_cfg["optimizer"],
        "n_gates_T": len(layout),
        "final": {
            "train_loss": final["train_loss"],
            "test_loss": final["test_loss"],
            "paper_train_loss_sq_trace_distance": 4 * final["train_loss"],
            "paper_test_loss_sq_trace_distance": 4 * final["test_loss"],
            "frobenius_distance_to_qft": frobenius,
            "success": None
            if frobenius is None
            else bool(frobenius < success_threshold),
            "success_frobenius_threshold": success_threshold,
            "iterations": final["iteration"],
            "stop_reason": trained["stop_reason"],
            "selected_restart": trained["selected_restart"],
            "restart_final_train_objectives": trained["restart_final_train_objectives"],
        },
        "trajectory": trained["trajectory"],
        "gate_changes_diamond": gate_changes(trained["initial_gates"], final_gates),
    }


def _run_photonic_compile(
    cfg: dict, run_dir: Path, status: dict, report_progress
) -> dict:
    data_cfg, model_cfg, training_cfg = cfg["data"], cfg["model"], cfg["training"]
    n_modes = int(data_cfg["n_modes"])
    n_photons = int(data_cfg["n_photons"])
    if n_photons != 2:
        # TODO: the success criterion and data generation are validated for
        # two photons only (permanent cross-check in tests/test_compiling_merlin.py).
        raise ValueError(f"photonic_compile supports n_photons=2, got {n_photons}")
    dimension = two_photon_dimension(n_modes)
    distribution = data_cfg["train_distribution"]
    status["dataset"] = {
        "name": "two_photon_state_pairs (synthetic, Phase 4 photonic compiling analog)",
        "splits": {
            "train": {
                "size": data_cfg["n_train"],
                "seed": cfg["seed"],
                "distribution": distribution,
            },
            "test": {
                "size": data_cfg["n_test"],
                "seed": data_cfg["test_seed"],
                "distribution": "haar",
            },
        },
        "preprocessing": f"targets = teacher interferometer (target_seed="
        f"{data_cfg['target_seed']}) applied to two-photon inputs, Fock dimension {dimension}",
        "subset": f"n_modes={n_modes}, n_photons={n_photons}",
    }
    status["selection"] = {
        "name": "phase_optimal_frobenius_one_photon",
        "direction": "minimize",
        "split": "train",
        "checkpoint": "last iteration (training stops at train_objective_tolerance)",
    }
    write_json(run_dir / "run_status.json", status)

    teacher = Interferometer(n_modes, n_photons)
    target = teacher_phases(teacher.n_phases, int(data_cfg["target_seed"]))
    set_phases(teacher, target)
    target_unitary = teacher.one_photon_unitary()
    train_inputs = training_inputs(
        distribution,
        int(data_cfg["n_train"]),
        dimension,
        seeded_generator(cfg["seed"], "train_inputs"),
    )
    test_inputs = photonic_haar_states(
        int(data_cfg["n_test"]),
        dimension,
        torch.Generator().manual_seed(int(data_cfg["test_seed"])),
    )
    with torch.no_grad():
        train_targets = teacher(train_inputs)
        test_targets = teacher(test_inputs)
    logger.info(
        "DATASET_READY | train=%d | test=%d | dimension=%d | distribution=%s",
        len(train_inputs),
        len(test_inputs),
        dimension,
        distribution,
    )

    model = Interferometer(n_modes, n_photons)
    initial = initial_student_phases(
        target,
        model_cfg["initialization"],
        model_cfg.get("perturbation_epsilon"),
        seeded_generator(cfg["seed"], "init"),
    )
    set_phases(model, initial)
    logger.info(
        "PHOTONIC_MODEL | photons=%d | modes=%d | phases=%d | computation_space=FOCK | "
        "measurement=amplitudes | initialization=%s | initial_frobenius=%.3e",
        n_photons,
        n_modes,
        model.n_phases,
        model_cfg["initialization"],
        phase_optimal_frobenius(model.one_photon_unitary(), target_unitary),
    )
    trained = train_interferometer(
        model,
        train_inputs,
        train_targets,
        test_inputs,
        test_targets,
        training_cfg,
        report_progress=report_progress,
    )
    final_phases = get_phases(model)
    torch.save(
        {
            "teacher_phases": target,
            "initial_phases": initial,
            "final_phases": final_phases,
        },
        run_dir / "final_phases.pt",
    )
    logger.info("ARTIFACT_WRITTEN | path=final_phases.pt")
    logger.info("EVALUATION_STARTED | split=test | metric=infidelity,frobenius")
    frobenius = phase_optimal_frobenius(model.one_photon_unitary(), target_unitary)
    threshold = float(cfg["evaluation"]["success_frobenius_threshold"])
    final = trained["trajectory"][-1]
    logger.info(
        "EVALUATION_COMPLETED | split=test | test_loss=%.3e | train_loss=%.3e | frobenius=%.3e",
        final["test_loss"],
        final["train_loss"],
        frobenius,
    )
    return {
        "experiment": "photonic_compile",
        "backend": "merlin",
        "n_modes": n_modes,
        "n_photons": n_photons,
        "fock_dimension": dimension,
        "n_train": int(data_cfg["n_train"]),
        "seed": int(cfg["seed"]),
        "train_distribution": distribution,
        "initialization": model_cfg["initialization"],
        "perturbation_epsilon": model_cfg.get("perturbation_epsilon"),
        "optimizer": training_cfg["optimizer"],
        "n_phases_T": model.n_phases,
        "photonic_setup": {
            "computation_space": "FOCK",
            "detector": "none (exact amplitudes; simulation only)",
            "photons": n_photons,
            "modes": n_modes,
            "input_state": f"{distribution} two-photon states (train), Haar two-photon states (test)",
            "encoding": "state vector input (StateVector, FOCK encoding)",
            "measurement": "MeasurementStrategy.amplitudes (complex Fock amplitudes)",
            "postselection": "none",
            "simulator": f"MerLin {ml_version()} analytic CPU simulation",
            "circuit": "universal MZI entangling layer + trainable phase column",
        },
        "final": {
            "train_objective": final["train_objective"],
            "train_loss": final["train_loss"],
            "test_loss": final["test_loss"],
            "frobenius_distance_to_target": frobenius,
            "success": bool(frobenius < threshold),
            "success_frobenius_threshold": threshold,
            "iterations": trained["iterations"],
            "stop_reason": trained["stop_reason"],
        },
        "trajectory": trained["trajectory"],
        "phase_changes": wrapped_phase_changes(initial, final_phases),
    }


_EXPERIMENTS = {
    "qcnn_phase": _run_qcnn_phase,
    "compile": _run_compile,
    "photonic_compile": _run_photonic_compile,
    "observable_baseline": _run_observable_baseline,
}


def train_and_evaluate(cfg: dict, run_dir: Path) -> None:
    """Run one configured training and write its evidence files.

    Parameters
    ----------
    cfg : dict
        Resolved config. Required top-level keys: ``experiment.name``,
        ``seed``, ``device``, ``num_threads``, ``data``, ``model``,
        ``training``, ``evaluation``.
    run_dir : pathlib.Path
        Timestamped output directory created by the shared runtime.

    Raises
    ------
    Exception
        Any failure is recorded in ``run_status.json`` and re-raised.
    """
    run_dir = Path(run_dir)
    status_path = run_dir / "run_status.json"
    config_path = run_dir / "config_snapshot.json"
    experiment = cfg["experiment"]["name"]
    if experiment not in _EXPERIMENTS:
        raise ValueError(
            f"Unknown experiment {experiment!r}; expected one of {sorted(_EXPERIMENTS)}"
        )
    if cfg["device"] != "cpu":
        # TODO: complex128 statevector kernels are only validated on CPU; MPS
        # has no complex128 support. Allow other devices once tested.
        raise ValueError(f"Only device 'cpu' is supported, got {cfg['device']!r}")
    status = {
        "schema_version": STATUS_SCHEMA_VERSION,
        "run_id": run_dir.name,
        "sweep_id": cfg.get("sweep_id"),
        "candidate": cfg.get("candidate"),
        "seed": cfg["seed"],
        "repetition": cfg.get("repetition", 0),
        "status": "RUNNING",
        "started_at": utc_now(),
        "completed_at": None,
        "code": git_state(REPO_ROOT),
        "dataset": {
            "name": None,
            "splits": None,
            "preprocessing": None,
            "subset": None,
        },
        "selection": {
            "name": None,
            "direction": None,
            "split": None,
            "checkpoint": None,
        },
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "config_sha256": sha256(config_path),
        "metrics_path": "metrics.json",
        "metrics_sha256": None,
        "error": None,
    }
    write_json(status_path, status)

    def report_progress(current: int, total: int, unit: str) -> None:
        # Read by a sweep coordinator to show natural-unit progress of a worker.
        status["progress"] = {"current": current, "total": total, "unit": unit}
        write_json(status_path, status)

    logger.info(
        "RUN_STARTED | run_id=%s | experiment=%s | seed=%s",
        status["run_id"],
        experiment,
        cfg["seed"],
    )
    try:
        torch.set_num_threads(int(cfg["num_threads"]))
        metrics = _EXPERIMENTS[experiment](cfg, run_dir, status, report_progress)
        write_json(run_dir / "metrics.json", metrics)
        status["metrics_sha256"] = sha256(run_dir / "metrics.json")
        logger.info("METRICS_WRITTEN | path=metrics.json")
        status.update(status="COMPLETED", completed_at=utc_now())
        write_json(status_path, status)
        logger.info("RUN_COMPLETED | run_id=%s", status["run_id"])
    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        write_json(status_path, status)
        logger.exception("RUN_FAILED | run_id=%s", status["run_id"])
        raise
