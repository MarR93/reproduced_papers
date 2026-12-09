"""Photonic (MerLin) trainable fidelity kernel: Phase 4 adaptation, not the paper.

The paper's kernel is ``|<psi(x; theta)|psi(x'; theta)>|^2`` with
``|psi(x; theta)> = U_phi(x) U(theta)|0>`` on qubits. The photonic counterpart
keeps that structure in a linear-optical interferometer with ``n`` photons in
``M`` modes:

    |psi(x; theta)> = P_L(x) W_{L-1} ... W_1 P_1(x) W_0 V(theta) |s>,

- ``|s>``: collision-free input, one photon on each even mode
  (``n = ceil(M / 2)``);
- ``V(theta)``: trainable rectangular MZI mesh, the analogue of the paper's
  ansatz ``U(theta)`` (applied before the feature map, as in the paper);
- ``W_i``: fixed MZI meshes with seeded random phases, the analogue of the
  Hadamard / entangling layers inside the gate feature maps. Without ``W_0``
  the first phase layer would only add a global phase to the Fock state
  ``|s>`` when ``V`` is the identity (feature-map-only control);
- ``P_l(x)``: phase shifters ``scale * x_j`` (radians) on modes ``0 .. len(layer) - 1``
  for the features listed in encoding layer ``l``.

The final fixed mesh after ``P_L`` is omitted on purpose: a fixed unitary
applied to every state cancels in the overlap.

States are taken as full Fock-space amplitudes (``ComputationSpace.FOCK``) and
the kernel is their Gram matrix. This equals the probability of detecting
``|s>`` at the output of the inversion circuit ``U(x')^dag U(x)`` (what
``merlin.FidelityKernel`` simulates); since ``|s>`` is collision-free, threshold
detectors identify that outcome exactly in the lossless setting. Both
statements are checked in ``tests/test_kernel_merlin.py``.
"""

from __future__ import annotations

import merlin as ml
import numpy as np
import torch

_COMPLEX_TO_REAL = {np.complex128: torch.float64, np.complex64: torch.float32}


def alternating_input_state(num_modes: int, num_photons: int) -> list[int]:
    """Return the collision-free input with photons on modes 0, 2, 4, ...

    Raises
    ------
    ValueError
        If the photons do not fit on the even modes.
    """
    even_modes = list(range(0, num_modes, 2))
    if num_photons > len(even_modes):
        raise ValueError(
            f"{num_photons} photons do not fit on the {len(even_modes)} even modes of a "
            f"{num_modes}-mode circuit"
        )
    state = [0] * num_modes
    for mode in even_modes[:num_photons]:
        state[mode] = 1
    return state


class MerlinFidelityKernel:
    """Trainable photonic fidelity kernel with the ``FidelityKernel`` interface.

    Parameters
    ----------
    num_modes : int
        Number of optical modes ``M``.
    num_photons : int
        Number of photons ``n`` (at least 2 for a scientific run).
    encoding_layers : list[list[int]]
        Feature indices encoded by each phase layer ``P_l``; feature
        ``encoding_layers[l][i]`` drives the phase shifter on mode ``i``.
    encoding_scale : float
        Phase per unit feature value.
    mixer_seeds : list[int]
        Seeds of the fixed meshes ``W_0 .. W_{L-1}``; one per encoding layer.
    trainable_mesh : bool
        ``True`` adds ``V(theta)``; ``False`` gives the feature-map-only kernel.
    dtype : numpy dtype
        Complex dtype of the amplitudes. Default value is ``numpy.complex128``.

    Raises
    ------
    ValueError
        If the layout is inconsistent (photon count, seeds, modes).
    """

    def __init__(
        self,
        num_modes: int,
        num_photons: int,
        encoding_layers: list[list[int]],
        encoding_scale: float,
        mixer_seeds: list[int],
        trainable_mesh: bool,
        dtype=np.complex128,
    ):
        if len(mixer_seeds) != len(encoding_layers):
            raise ValueError(
                f"need one mixer seed per encoding layer, got {len(mixer_seeds)} seeds for "
                f"{len(encoding_layers)} layers"
            )
        for layer in encoding_layers:
            if not 0 < len(layer) <= num_modes:
                raise ValueError(
                    f"encoding layer {layer} does not fit on {num_modes} modes"
                )
        self.num_modes = num_modes
        self.num_photons = num_photons
        self.encoding_layers = [list(map(int, layer)) for layer in encoding_layers]
        self.encoding_scale = float(encoding_scale)
        self.mixer_seeds = [int(seed) for seed in mixer_seeds]
        self.trainable_mesh = trainable_mesh
        self.dtype = dtype
        self.input_state = alternating_input_state(num_modes, num_photons)
        self._feature_index = np.concatenate(
            [np.asarray(layer) for layer in self.encoding_layers]
        )
        self.layer = ml.QuantumLayer(
            input_size=int(self._feature_index.size),
            builder=self._builder(),
            input_state=self.input_state,
            n_photons=num_photons,
            measurement_strategy=ml.MeasurementStrategy.amplitudes(
                computation_space=ml.ComputationSpace.FOCK
            ),
            dtype=_COMPLEX_TO_REAL[dtype],
        )
        self.layer.eval()
        parameters = list(self.layer.parameters())
        if trainable_mesh and len(parameters) != 1:
            raise RuntimeError(
                f"expected one trainable tensor (the MZI mesh), found {len(parameters)}"
            )
        if not trainable_mesh and parameters:
            raise RuntimeError("feature-map-only kernel must have no trainable phases")
        self._theta = parameters[0] if parameters else None

    def _builder(self) -> ml.CircuitBuilder:
        builder = ml.CircuitBuilder(n_modes=self.num_modes)
        if self.trainable_mesh:
            builder.add_entangling_layer(trainable=True, name="theta")
        for index, (layer, seed) in enumerate(
            zip(self.encoding_layers, self.mixer_seeds, strict=True)
        ):
            builder.add_entangling_layer(trainable=False, seed=seed, name=f"w{index}")
            # The phase scale is applied in ``prepare`` and the builder keeps
            # scale 1: with merlin 0.4.1 an encoding prefix ending in a digit
            # (e.g. "px0") silently drops ``scale`` (LOG.md, MerLin API notes).
            builder.add_angle_encoding(
                modes=list(range(len(layer))),
                name=f"enc{chr(ord('a') + index)}",
                scale=1.0,
            )
        return builder

    @property
    def num_parameters(self) -> int:
        return 0 if self._theta is None else int(self._theta.numel())

    @property
    def fock_dimension(self) -> int:
        return int(self.layer.output_size)

    def prepare(self, features: np.ndarray) -> np.ndarray:
        """Return the phases ``scale * x`` in phase-layer order.

        Shape ``(m, sum(len(layer)))``; column ``i`` of layer ``l`` drives the
        phase shifter on mode ``i`` of ``P_l``.
        """
        features = np.asarray(features, dtype=float)
        if features.ndim != 2 or features.shape[1] <= self._feature_index.max():
            raise ValueError(
                f"features of shape {features.shape} do not cover encoding indices "
                f"up to {self._feature_index.max()}"
            )
        return self.encoding_scale * features[:, self._feature_index]

    def states(self, prepared: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Return Fock amplitudes of ``|psi(x; theta)>``, shape ``(m, fock_dim)``."""
        theta = np.asarray(theta, dtype=float)
        if theta.size != self.num_parameters:
            raise ValueError(
                f"theta has {theta.size} entries, kernel has {self.num_parameters}"
            )
        real_dtype = _COMPLEX_TO_REAL[self.dtype]
        with torch.no_grad():
            if self._theta is not None:
                self._theta.copy_(torch.as_tensor(theta, dtype=real_dtype))
            amplitudes = self.layer(torch.as_tensor(prepared, dtype=real_dtype))
        return amplitudes.numpy().astype(self.dtype, copy=False)

    def matrix(
        self,
        prepared_rows: np.ndarray,
        theta: np.ndarray,
        prepared_columns: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return the kernel matrix; the symmetric train kernel has diagonal 1."""
        rows = self.states(prepared_rows, theta)
        if prepared_columns is None:
            kernel = np.abs(rows.conj() @ rows.T) ** 2
            np.fill_diagonal(kernel, 1.0)
            return kernel
        columns = self.states(prepared_columns, theta)
        return np.abs(rows.conj() @ columns.T) ** 2

    def hardware_description(self) -> dict:
        """Hardware-aware fields recorded in ``metrics.json``."""
        return {
            "backend": "merlin",
            "merlin_version": ml.__version__,
            "computation_space": "FOCK amplitudes (state overlap); equivalent to "
            "threshold detection of |s> on the inversion circuit",
            "detector_model": "threshold (lossless, ideal)",
            "num_photons": self.num_photons,
            "num_modes": self.num_modes,
            "input_state": self.input_state,
            "fock_dimension": self.fock_dimension,
            "encoding": {
                "type": "phase shifters (add_angle_encoding)",
                "layers": self.encoding_layers,
                "scale": self.encoding_scale,
            },
            "fixed_mixers": {
                "type": "MZI mesh, seeded random phases",
                "seeds": self.mixer_seeds,
            },
            "trainable_mesh": "rectangular MZI mesh before the feature map"
            if self.trainable_mesh
            else "none",
            "measurement_strategy": "MeasurementStrategy.amplitudes(FOCK); kernel = "
            "|<psi(x)|psi(x')>|^2",
            "postselection": "none",
            "simulator": "MerLin analytic (SLOS), shots = 0",
        }


def build_merlin_kernel(kernel_cfg: dict, trainable_mesh: bool, dtype):
    """Instantiate ``MerlinFidelityKernel`` from the ``kernel`` config block.

    Parameters
    ----------
    kernel_cfg : dict
        Needs ``num_modes``, ``num_photons``, ``encoding_layers``,
        ``encoding_scale`` and ``mixer_seeds``.
    trainable_mesh : bool
        Whether to include ``V(theta)``.
    dtype : numpy dtype
        Complex dtype.

    Raises
    ------
    KeyError
        If a required key is missing.
    """
    return MerlinFidelityKernel(
        num_modes=int(kernel_cfg["num_modes"]),
        num_photons=int(kernel_cfg["num_photons"]),
        encoding_layers=kernel_cfg["encoding_layers"],
        encoding_scale=float(kernel_cfg["encoding_scale"]),
        mixer_seeds=kernel_cfg["mixer_seeds"],
        trainable_mesh=trainable_mesh,
        dtype=dtype,
    )
