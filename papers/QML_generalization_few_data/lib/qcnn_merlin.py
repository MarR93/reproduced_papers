"""MerLin photonic QCNN for the cluster-phase task (Phase 4 adaptation).

This is a photonic *adaptation*, not part of the reproduction of the paper's
qubit QCNN (:mod:`lib.qcnn`).

Mapping of the quantum data (paper's ``n``-qubit ground state, big-endian):
the ``2**n`` amplitudes are reshaped to a ``side x side`` array with
``side = 2**(n/2)``. Row index = first ``n/2`` qubits, column index = last
``n/2`` qubits. MerLin's :class:`merlin.models.QCNNClassifier` loads that
array as a two-photon state: photon 1 in mode ``row`` of register 1 (modes
``0..side-1``), photon 2 in mode ``side + col`` of register 2. The binary
digits of a photon's mode index carry the corresponding qubits.

Architecture: ``conv_pool_stages`` levels of ``QConv(2, 2)`` (windows on mode
pairs ``(0,1), (2,3), ...``), ``QConv(2, 1)`` (every adjacent pair; the two
convolutions mirror the paper's even-pair then odd-pair convolution) and
``QPool(2)`` (one mode per window measured, branches recombined by
probability); each convolution has one beam-splitter parameter per register,
shared by every window of that register. Then ``QDense``: a trainable
interferometer over the remaining modes, read out as Fock-space probabilities
with photon-number resolution, as hard-coded in MerLin's QCNN. With
``conv_pool_stages = 0`` the model is a single universal two-photon
interferometer over all ``2 side`` modes (no sharing, no pooling). The classifier's
classical ``Linear`` readout is replaced by a fixed
:class:`merlin.ModGrouping` of the dense-stage outcome probabilities into the
4 phase outcomes, so that (i) every trainable parameter is photonic (the
paper's theory counts trainable quantum gates), and (ii) the model outputs 4
outcome probabilities, so that the paper's loss (Eq. 12) and the
least-probable-outcome prediction from :mod:`lib.qcnn` apply unchanged.

The trainable parameters are MerLin's own phase tensors (re-initialized from
the run's seeded generator); :mod:`lib.training` checkpoints and restores them
through a flat parameter vector, as for the qubit QCNN.
"""

from __future__ import annotations

import math

import merlin as ml
import torch
from merlin.models import QCNNClassifier
from torch import nn

N_OUTCOMES = 4


def photonic_side(n_qubits: int) -> int:
    """Modes per register, ``2**(n/2)``; ``n`` must be even."""
    if n_qubits % 2:
        raise ValueError(f"Photonic QCNN needs an even n_qubits, got {n_qubits}")
    return 2 ** (n_qubits // 2)


def flat_states_to_images(states: torch.Tensor, n_qubits: int) -> torch.Tensor:
    """``(batch, 2**n)`` big-endian states to ``(batch, 1, side, side)`` arrays.

    Entry ``[b, 0, r, c]`` is the amplitude of the basis state whose first
    ``n/2`` qubits spell ``r`` and last ``n/2`` qubits spell ``c``.
    """
    if torch.is_complex(states):
        if states.imag.abs().max() > 1e-12:
            raise ValueError("Photonic QCNN input states must be real")
        states = states.real
    side = photonic_side(n_qubits)
    if states.shape[-1] != side * side:
        raise ValueError(
            f"Expected states of dimension {side * side}, got {states.shape[-1]}"
        )
    return states.reshape(-1, 1, side, side)


class PhotonicQCNN(nn.Module):
    """Two-photon MerLin QCNN mapping an ``n``-qubit state to 4 probabilities.

    Parameters
    ----------
    n_qubits : int
        Number of qubits of the input states (even).
    conv_pool_stages : int
        Number of ``QConv(2, 2)`` + ``QConv(2, 1)`` + ``QPool(2)`` levels
        before ``QDense``. Each halves the modes per register; ``0`` gives the
        dense-only universal interferometer.
    generator : torch.Generator
        Seeded generator for the initial phases, uniform in ``[0, 2 pi)``
        (same convention as :class:`lib.qcnn.QCNN`).

    Attributes
    ----------
    n_blocks : int
        Number of trainable phases (the photonic count of trainable
        components; logged in the ``blocks`` field by the training loop).
    max_reuse : int
        Largest number of beam-splitter windows sharing one parameter, the
        photonic ``M``.
    """

    def __init__(
        self, n_qubits: int, *, conv_pool_stages: int, generator: torch.Generator
    ) -> None:
        super().__init__()
        self.n_qubits = int(n_qubits)
        self.side = photonic_side(self.n_qubits)
        if conv_pool_stages < 0 or self.side % 2**conv_pool_stages:
            raise ValueError(
                f"conv_pool_stages={conv_pool_stages} incompatible with "
                f"{self.side} modes per register"
            )
        stages = [
            QCNNClassifier.QConv(kernel_size=2, stride=2),
            QCNNClassifier.QConv(kernel_size=2, stride=1),
            QCNNClassifier.QPool(kernel_size=2),
        ] * conv_pool_stages + [QCNNClassifier.QDense()]
        classifier = QCNNClassifier(
            (self.side, self.side), N_OUTCOMES, stages=stages
        ).double()
        dense_outcomes = classifier.layers.QDense.output_size
        classifier.layers.Readout = ml.ModGrouping(dense_outcomes, N_OUTCOMES)
        self.dense_outcomes = int(dense_outcomes)
        self.dense_modes = 2 * (self.side // 2**conv_pool_stages)
        self.conv_pool_stages = int(conv_pool_stages)
        with torch.no_grad():
            for parameter in classifier.parameters():
                initial = torch.rand(
                    parameter.shape, generator=generator, dtype=torch.float64
                )
                parameter.copy_(2 * math.pi * initial)
        self.classifier = classifier
        self.n_blocks = sum(parameter.numel() for parameter in self.parameters())
        # Most windows sharing one parameter: the stride-1 convolution of the
        # first level has side - 1 windows per register; dense-only: no reuse.
        self.max_reuse = self.side - 1 if conv_pool_stages else 1

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """Outcome probabilities ``(batch, 4)`` for flat real input states."""
        images = flat_states_to_images(states, self.n_qubits).to(torch.float64)
        return self.classifier(images)


def phase_changes(initial: torch.Tensor, final: torch.Tensor) -> list[float]:
    """Per-phase change ``|final - initial|`` wrapped to ``[0, pi]``.

    Photonic counterpart of the per-gate change ``Delta_t`` of Theorem 3
    (each trainable phase sets one beam splitter or phase shifter).
    """
    difference = torch.remainder(final - initial + math.pi, 2 * math.pi) - math.pi
    return difference.abs().tolist()
