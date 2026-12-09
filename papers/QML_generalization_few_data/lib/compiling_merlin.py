"""Photonic compiling analog with MerLin (Phase 4 adaptation, not the paper).

The paper learns an ``n``-qubit unitary (the QFT) from ``N`` input/output
state pairs (Figs. 3, 4). The photonic analog learns an ``m``-mode linear
interferometer ``U*`` from ``N`` pairs of **two-photon** states
``(psi_i, U* psi_i)``, where ``U*`` acts on the two-photon Fock space of
dimension ``D = C(m + 1, 2)`` through its symmetric tensor representation.

- Trainable model: MerLin ``CircuitBuilder`` with one universal MZI
  entangling layer followed by a column of trainable phase shifters
  (``m (m - 1) + m = m**2`` phases, the dimension of ``U(m)``), read out as
  complex Fock amplitudes (``MeasurementStrategy.amplitudes`` in ``FOCK``).
- Target ``U*``: the same mesh with phases drawn from ``data.target_seed``
  (a "teacher", realizable by construction). The paper's target is the QFT;
  the photonic Fourier interferometer is not used because the mesh cannot be
  initialized near it without a decomposition and random-init training does
  not fit it (LOG.md, Phase 4 probes).
- Training inputs: ``fock_basis`` (``N`` distinct two-photon Fock basis
  states, the analog of computational-basis inputs) or ``haar`` (Haar-random
  states of the two-photon space). Test inputs: Haar-random states.
- Objective (ambiguity A1, as for the qubit compiler): phase-sensitive
  ``1 - |mean_i <phi_i|V psi_i>|^2``; the reported losses are the paper's
  phase-blind risk ``1 - mean_i |<phi_i|V psi_i>|^2``.
- Success: phase-optimal squared Frobenius distance of the one-photon
  unitaries, ``min_a ||U - e^{ia} U*||_F^2 = 2 m - 2 |Tr(U*^dag U)|``, below
  ``evaluation.success_frobenius_threshold`` (paper: 1e-5).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable

import merlin as ml
import numpy as np
import torch
from merlin.core import EncodingSpace, StateVector
from torch import nn

logger = logging.getLogger(__name__)

TRAIN_DISTRIBUTIONS = ("fock_basis", "haar")


def two_photon_dimension(n_modes: int) -> int:
    """Dimension ``C(m + 1, 2)`` of the two-photon Fock space on ``m`` modes."""
    return math.comb(n_modes + 1, 2)


def _mesh_builder(n_modes: int) -> ml.CircuitBuilder:
    builder = ml.CircuitBuilder(n_modes=n_modes)
    builder.add_entangling_layer()
    builder.add_rotations(trainable=True)
    return builder


def _amplitude_layer(n_modes: int, n_photons: int) -> ml.QuantumLayer:
    return ml.QuantumLayer(
        builder=_mesh_builder(n_modes),
        n_photons=n_photons,
        measurement_strategy=ml.MeasurementStrategy.amplitudes(
            computation_space=ml.ComputationSpace.FOCK
        ),
        dtype=torch.float64,
    )


def _as_tensor(output) -> torch.Tensor:
    return output.tensor if isinstance(output, StateVector) else output


class Interferometer(nn.Module):
    """Trainable ``m``-mode MZI mesh acting on ``n_photons``-photon states.

    Parameters
    ----------
    n_modes : int
        Number of optical modes ``m``.
    n_photons : int
        Photons per input state (2 for the experiments).

    Attributes
    ----------
    n_phases : int
        Number of trainable phases (``m**2``), the photonic ``T``.
    """

    def __init__(self, n_modes: int, n_photons: int) -> None:
        super().__init__()
        self.n_modes = int(n_modes)
        self.n_photons = int(n_photons)
        self.layer = _amplitude_layer(self.n_modes, self.n_photons)
        # One-photon copy of the same mesh, used only to read out the m x m
        # unitary (column j = output amplitudes for one photon in mode j).
        self._probe = _amplitude_layer(self.n_modes, 1)
        for parameter in self._probe.parameters():
            parameter.requires_grad_(False)
        self.n_phases = sum(parameter.numel() for parameter in self.layer.parameters())

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """Output Fock amplitudes ``(batch, D)`` for input amplitudes ``(batch, D)``."""
        vector = StateVector.from_tensor(
            states,
            encoding=EncodingSpace.FOCK,
            n_modes=self.n_modes,
            n_photons=self.n_photons,
        )
        return _as_tensor(self.layer(vector))

    def one_photon_unitary(self) -> torch.Tensor:
        """The ``m x m`` unitary implemented by the mesh."""
        trained = list(self.layer.parameters())
        probe = list(self._probe.parameters())
        if [p.shape for p in trained] != [p.shape for p in probe]:
            raise RuntimeError("Probe and model meshes have different parameters")
        with torch.no_grad():
            for target, source in zip(probe, trained):
                target.copy_(source)
            basis = StateVector.from_tensor(
                torch.eye(self.n_modes, dtype=torch.complex128),
                encoding=EncodingSpace.FOCK,
                n_modes=self.n_modes,
                n_photons=1,
            )
            columns = _as_tensor(self._probe(basis))
        return columns.T.contiguous()


def set_phases(model: Interferometer, phases: torch.Tensor) -> None:
    """Load a flat phase vector into the mesh (``model.parameters()`` order)."""
    offset = 0
    with torch.no_grad():
        for parameter in model.layer.parameters():
            size = parameter.numel()
            parameter.copy_(phases[offset : offset + size].view_as(parameter))
            offset += size
    if offset != phases.numel():
        raise ValueError(f"Expected {offset} phases, got {phases.numel()}")


def get_phases(model: Interferometer) -> torch.Tensor:
    """Flat copy of the mesh phases."""
    return torch.cat([p.detach().reshape(-1) for p in model.layer.parameters()]).clone()


def haar_states(count: int, dimension: int, generator: torch.Generator) -> torch.Tensor:
    """Haar-random pure states (normalized complex Gaussian vectors)."""
    real = torch.randn(count, dimension, generator=generator, dtype=torch.float64)
    imaginary = torch.randn(count, dimension, generator=generator, dtype=torch.float64)
    states = torch.complex(real, imaginary)
    return states / states.norm(dim=1, keepdim=True)


def training_inputs(
    distribution: str, count: int, dimension: int, generator: torch.Generator
) -> torch.Tensor:
    """``count`` training states of the given distribution.

    Raises
    ------
    ValueError
        If the distribution is unknown or ``fock_basis`` asks for more states
        than the basis has.
    """
    if distribution == "haar":
        return haar_states(count, dimension, generator)
    if distribution == "fock_basis":
        if count > dimension:
            raise ValueError(f"Only {dimension} Fock basis states, asked for {count}")
        chosen = torch.randperm(dimension, generator=generator)[:count]
        return torch.eye(dimension, dtype=torch.complex128)[chosen]
    raise ValueError(
        f"Unknown train_distribution {distribution!r}; expected one of {TRAIN_DISTRIBUTIONS}"
    )


def overlaps(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """``<phi_i | V psi_i>`` per state."""
    return (targets.conj() * outputs).sum(dim=1)


def phase_sensitive_objective(outputs, targets) -> torch.Tensor:
    """``1 - |mean_i <phi_i|V psi_i>|^2`` (optimized; ambiguity A1)."""
    return 1 - overlaps(outputs, targets).mean().abs() ** 2


def phase_blind_loss(outputs, targets) -> torch.Tensor:
    """Paper's risk: ``1 - mean_i |<phi_i|V psi_i>|^2`` (reported)."""
    return 1 - (overlaps(outputs, targets).abs() ** 2).mean()


def phase_optimal_frobenius(unitary: torch.Tensor, target: torch.Tensor) -> float:
    """``min_a ||U - e^{ia} U*||_F^2 = 2 m - 2 |Tr(U*^dag U)|``."""
    trace = torch.trace(target.conj().T @ unitary)
    return float(2 * unitary.shape[0] - 2 * trace.abs())


def train_interferometer(
    model: Interferometer,
    train_inputs: torch.Tensor,
    train_targets: torch.Tensor,
    test_inputs: torch.Tensor,
    test_targets: torch.Tensor,
    training_cfg: dict,
    *,
    report_progress: Callable[[int, int, str], None],
) -> dict:
    """Adam on the phase-sensitive objective until tolerance or max iterations.

    Required keys in ``training_cfg``: ``optimizer`` (``adam``),
    ``learning_rate``, ``max_iterations``, ``train_objective_tolerance``,
    ``record_every``.

    Returns
    -------
    dict
        ``trajectory`` (iteration, train objective, phase-blind train and
        test losses every ``record_every`` iterations and at the end),
        ``stop_reason`` and ``iterations``.
    """
    if training_cfg["optimizer"] != "adam":
        raise ValueError(
            f"Photonic compiling supports optimizer 'adam', got {training_cfg['optimizer']!r}"
        )
    max_iterations = int(training_cfg["max_iterations"])
    tolerance = float(training_cfg["train_objective_tolerance"])
    record_every = int(training_cfg["record_every"])
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(training_cfg["learning_rate"])
    )
    trajectory: list[dict] = []

    def record(iteration: int, objective: float) -> None:
        with torch.no_grad():
            train_loss = float(phase_blind_loss(model(train_inputs), train_targets))
            test_loss = float(phase_blind_loss(model(test_inputs), test_targets))
        trajectory.append(
            {
                "iteration": iteration,
                "train_objective": objective,
                "train_loss": train_loss,
                "test_loss": test_loss,
            }
        )
        logger.info(
            "TRAJECTORY_RECORDED | iteration=%d | train_objective=%.3e | "
            "train_loss=%.3e | test_loss=%.3e",
            iteration,
            objective,
            train_loss,
            test_loss,
        )

    logger.info(
        "TRAINING_STARTED | model=photonic_interferometer | optimizer=adam | "
        "n_train=%d | phases=%d | max_iterations=%d",
        len(train_inputs),
        model.n_phases,
        max_iterations,
    )
    stop_reason = "max_iterations"
    iteration = 0
    objective = float("nan")
    for iteration in range(1, max_iterations + 1):
        optimizer.zero_grad()
        loss = phase_sensitive_objective(model(train_inputs), train_targets)
        loss.backward()
        optimizer.step()
        objective = float(loss.detach())
        logger.info(
            "TRAIN_ITERATION_COMPLETED | iteration=%d/%d | train_objective=%.6e",
            iteration,
            max_iterations,
            objective,
        )
        report_progress(iteration, max_iterations, "iterations")
        if objective < tolerance:
            stop_reason = "tolerance"
            break
        if iteration % record_every == 0 and iteration < max_iterations:
            record(iteration, objective)
    with torch.no_grad():
        final_objective = float(
            phase_sensitive_objective(model(train_inputs), train_targets)
        )
    record(iteration, final_objective)
    return {
        "trajectory": trajectory,
        "stop_reason": stop_reason,
        "iterations": iteration,
    }


def initial_student_phases(
    teacher_phases: torch.Tensor,
    initialization: str,
    epsilon: float | None,
    generator: torch.Generator,
) -> torch.Tensor:
    """Student phases: ``random`` (uniform in [0, 2 pi)) or ``near_teacher``.

    ``near_teacher`` adds independent Gaussian noise of standard deviation
    ``epsilon`` to every teacher phase (photonic counterpart of the paper's
    perturbed-solution initialization of Fig. 4).
    """
    if initialization == "random":
        return (
            2
            * math.pi
            * torch.rand(teacher_phases.shape, generator=generator, dtype=torch.float64)
        )
    if initialization == "near_teacher":
        if epsilon is None:
            raise ValueError("near_teacher initialization needs perturbation_epsilon")
        noise = torch.randn(
            teacher_phases.shape, generator=generator, dtype=torch.float64
        )
        return teacher_phases + float(epsilon) * noise
    raise ValueError(
        f"Unknown initialization {initialization!r}; expected 'random' or 'near_teacher'"
    )


def teacher_phases(n_phases: int, target_seed: int) -> torch.Tensor:
    """Target phases, uniform in ``[0, 2 pi)``, fixed by ``target_seed``."""
    generator = torch.Generator().manual_seed(int(target_seed))
    return 2 * math.pi * torch.rand(n_phases, generator=generator, dtype=torch.float64)


def wrapped_phase_changes(initial: torch.Tensor, final: torch.Tensor) -> list[float]:
    """``|final - initial|`` per phase, wrapped to ``[0, pi]``."""
    difference = torch.remainder(final - initial + math.pi, 2 * math.pi) - math.pi
    return difference.abs().tolist()


def seeded_generator(seed: int, purpose: str) -> torch.Generator:
    """Independent torch generator per (run seed, purpose)."""
    digest = np.random.SeedSequence([int(seed), sum(map(ord, purpose))])
    return torch.Generator().manual_seed(int(digest.generate_state(1)[0]))
