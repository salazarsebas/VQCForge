"""Amplitude Encoding: encodes 2^n features into n qubits via state preparation."""

from __future__ import annotations

import numpy as np
import pennylane as qml

from .base import BaseEncoding


class AmplitudeEncoding(BaseEncoding):
    """Encodes a vector x of length 2^n_qubits as the amplitude vector of a quantum state.

    Advantage: exponentially more information per qubit than angle encoding.
    Disadvantage: generic state preparation has O(2^n) gate complexity.
    """

    def __init__(self, n_qubits: int, normalize: bool = True, pad_with: float = 0.0):
        super().__init__(n_qubits)
        self.normalize = normalize
        self.pad_with = pad_with

    def circuit(self, x: np.ndarray) -> None:
        qml.AmplitudeEmbedding(
            x,
            wires=range(self.n_qubits),
            normalize=self.normalize,
            pad_with=self.pad_with,
        )

    @property
    def n_input_features(self) -> int:
        return 2**self.n_qubits
