"""IQP Encoding: Instantaneous Quantum Polynomial feature map."""

from __future__ import annotations

import numpy as np
import pennylane as qml

from .base import BaseEncoding


class IQPEncoding(BaseEncoding):
    """IQP feature map with first- and second-order (cross) terms.

    Implements: H^n · diag(exp(i x_i Z_i)) · diag(exp(i x_i x_j ZZ_ij)) · H^n
    repeated n_layers times.

    Reference: Havlicek et al., Nature 2019.
    """

    def __init__(self, n_qubits: int, n_layers: int = 2, include_cross_terms: bool = True):
        super().__init__(n_qubits)
        self.n_layers = n_layers
        self.include_cross_terms = include_cross_terms

    def circuit(self, x: np.ndarray) -> None:
        pattern = None
        if self.include_cross_terms:
            pattern = [[i, j] for i in range(self.n_qubits) for j in range(i + 1, self.n_qubits)]

        qml.IQPEmbedding(
            x,
            wires=range(self.n_qubits),
            n_repeats=self.n_layers,
            pattern=pattern,
        )

    @property
    def n_input_features(self) -> int:
        return self.n_qubits
