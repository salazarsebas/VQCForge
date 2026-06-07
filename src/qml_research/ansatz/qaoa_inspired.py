"""QAOA-Inspired Ansatz - alternating cost and mixer layers for classification."""

from __future__ import annotations

import numpy as np
import pennylane as qml

from .base import BaseAnsatz


class QAOAInspiredAnsatz(BaseAnsatz):
    """QAOA-inspired ansatz with alternating ZZ cost and RX mixer layers.

    Each layer applies:
    - Cost layer: exp(-i * gamma * sum_{ij} ZZ_{ij})
    - Mixer layer: exp(-i * beta * sum_i X_i)

    Supports custom graph connectivity or defaults to a linear chain.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int,
        edges: list[tuple[int, int]] | None = None,
    ):
        super().__init__(n_qubits, n_layers)
        if edges is None:
            self.edges = [(i, i + 1) for i in range(n_qubits - 1)]
        else:
            self.edges = edges

    def circuit(self, params: np.ndarray) -> None:
        # Initialize in uniform superposition
        for i in range(self.n_qubits):
            qml.Hadamard(wires=i)

        for layer in range(self.n_layers):
            gamma = params[layer, 0]
            beta = params[layer, 1]
            for i, j in self.edges:
                qml.IsingZZ(2 * gamma, wires=[i, j])
            for i in range(self.n_qubits):
                qml.RX(2 * beta, wires=i)

    @property
    def param_shape(self) -> tuple[int, int]:
        return (self.n_layers, 2)  # (gamma, beta) per layer
