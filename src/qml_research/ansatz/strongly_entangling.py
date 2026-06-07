"""Strongly Entangling Layers - high-expressibility variational ansatz."""

from __future__ import annotations

import numpy as np
import pennylane as qml

from .base import BaseAnsatz


class StronglyEntanglingAnsatz(BaseAnsatz):
    """Ansatz with arbitrary rotations and increasing-range entanglement.

    Each layer applies Rot(phi, theta, omega) on each qubit, followed by CNOTs
    with ranges that vary across layers to maximize entanglement coverage.

    Reference: Schuld et al., PRA 2020.
    """

    def __init__(self, n_qubits: int, n_layers: int, ranges: list[int] | None = None):
        super().__init__(n_qubits, n_layers)
        self.ranges = ranges

    def circuit(self, params: np.ndarray) -> None:
        qml.StronglyEntanglingLayers(params, wires=range(self.n_qubits), ranges=self.ranges)

    @property
    def param_shape(self) -> tuple[int, int, int]:
        return (self.n_layers, self.n_qubits, 3)
