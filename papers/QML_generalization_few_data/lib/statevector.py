"""Batched pure-state simulation helpers shared by the QCNN and the compiler.

Convention used everywhere in this paper folder: an ``n``-qubit state is a
tensor of shape ``(batch, 2, ..., 2)`` (``n`` axes of size 2), axis ``1 + q``
is qubit ``q``, and qubit 0 is the most significant bit of the computational
basis index (big-endian). A flat vector of length ``2**n`` reshapes to this
layout with ``reshape(batch, *[2] * n)``.

Two-qubit gates are ``4 x 4`` matrices acting on ``(qubit_a, qubit_b)`` with
``qubit_a`` as the more significant bit of the 4-dimensional local index.
"""

from __future__ import annotations

import math

import torch


def to_tensor_state(flat_states: torch.Tensor, n_qubits: int) -> torch.Tensor:
    """Reshape flat states ``(batch, 2**n)`` into ``(batch, 2, ..., 2)``.

    Parameters
    ----------
    flat_states : torch.Tensor
        States with shape ``(batch, 2**n_qubits)``.
    n_qubits : int
        Number of qubits.

    Returns
    -------
    torch.Tensor
        View with one axis per qubit.

    Raises
    ------
    ValueError
        If the trailing dimension is not ``2**n_qubits``.
    """
    if flat_states.shape[-1] != 2**n_qubits:
        raise ValueError(
            f"Expected trailing dimension {2**n_qubits}, got {flat_states.shape[-1]}"
        )
    return flat_states.reshape(flat_states.shape[0], *([2] * n_qubits))


def to_flat_state(tensor_states: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`to_tensor_state`."""
    return tensor_states.reshape(tensor_states.shape[0], -1)


def apply_two_qubit_gate(
    states: torch.Tensor, gate: torch.Tensor, qubit_a: int, qubit_b: int
) -> torch.Tensor:
    """Apply a ``4 x 4`` gate to qubits ``(qubit_a, qubit_b)`` of a batch.

    Parameters
    ----------
    states : torch.Tensor
        Tensor states ``(batch, 2, ..., 2)``.
    gate : torch.Tensor
        Complex ``4 x 4`` matrix; ``qubit_a`` is its more significant bit.
    qubit_a, qubit_b : int
        Distinct qubit indices.

    Returns
    -------
    torch.Tensor
        New tensor states with the same shape.
    """
    if qubit_a == qubit_b:
        raise ValueError("Two-qubit gate needs two distinct qubits")
    axis_a, axis_b = 1 + qubit_a, 1 + qubit_b
    moved = torch.movedim(states, (axis_a, axis_b), (-2, -1))
    leading_shape = moved.shape[:-2]
    updated = moved.reshape(-1, 4) @ gate.transpose(0, 1)
    updated = updated.reshape(*leading_shape, 2, 2)
    return torch.movedim(updated, (-2, -1), (axis_a, axis_b))


def two_qubit_marginal_probabilities(
    states: torch.Tensor, qubit_a: int, qubit_b: int
) -> torch.Tensor:
    """Computational-basis outcome probabilities of two qubits.

    All other qubits are traced out. By the deferred-measurement principle this
    equals the outcome distribution of a circuit whose other qubits were
    measured earlier and never acted on again.

    Parameters
    ----------
    states : torch.Tensor
        Tensor states ``(batch, 2, ..., 2)``.
    qubit_a, qubit_b : int
        Measured qubits; outcome index is ``2 * bit_a + bit_b``.

    Returns
    -------
    torch.Tensor
        Real tensor ``(batch, 4)`` of probabilities.
    """
    moved = torch.movedim(states, (1 + qubit_a, 1 + qubit_b), (1, 2))
    probabilities = (moved.abs() ** 2).reshape(moved.shape[0], 4, -1).sum(dim=-1)
    return probabilities


def unitary_channel_diamond_distance(
    unitary_a: torch.Tensor, unitary_b: torch.Tensor
) -> float:
    """Diamond distance between the channels ``rho -> A rho A^dag`` and ``B``.

    This is the distance ``Delta_t`` of the paper's Theorem 3. For unitary
    channels it equals ``2 sqrt(1 - r**2)``, where ``r`` is the distance from
    the origin to the convex hull of the eigenvalues of ``A^dag B`` (all on the
    unit circle). It is insensitive to a global phase.

    Parameters
    ----------
    unitary_a, unitary_b : torch.Tensor
        Square unitary matrices of equal size.

    Returns
    -------
    float
        Value in ``[0, 2]``.
    """
    product = unitary_a.conj().transpose(0, 1) @ unitary_b
    phases = torch.sort(torch.angle(torch.linalg.eigvals(product))).values
    gaps = torch.diff(phases, append=phases[:1] + 2 * torch.pi)
    occupied_arc = 2 * torch.pi - float(gaps.max())
    if occupied_arc >= torch.pi:
        return 2.0
    hull_distance = math.cos(occupied_arc / 2)
    return float(2.0 * (max(0.0, 1.0 - hull_distance**2)) ** 0.5)


def two_qubit_environment(
    forward_states: torch.Tensor,
    backward_states: torch.Tensor,
    qubit_a: int,
    qubit_b: int,
) -> torch.Tensor:
    """Environment ``E`` of a gate slot so that ``sum_i <b_i|G|a_i> = Tr(G E)``.

    ``E[x, y] = sum_i sum_rest a_i[x, rest] * conj(b_i[y, rest])`` with ``x, y``
    the 4-dimensional local indices of ``(qubit_a, qubit_b)``.

    Parameters
    ----------
    forward_states : torch.Tensor
        States ``a_i`` just before the gate slot, ``(batch, 2, ..., 2)``.
    backward_states : torch.Tensor
        States ``b_i`` just after the gate slot propagated backwards from the
        targets, same shape.
    qubit_a, qubit_b : int
        Qubits of the gate slot.

    Returns
    -------
    torch.Tensor
        Complex ``4 x 4`` environment matrix.
    """
    axes = (1 + qubit_a, 1 + qubit_b)
    forward = torch.movedim(forward_states, axes, (1, 2)).reshape(
        forward_states.shape[0], 4, -1
    )
    backward = torch.movedim(backward_states, axes, (1, 2)).reshape(
        backward_states.shape[0], 4, -1
    )
    return torch.einsum("bxr,byr->xy", forward, backward.conj())
