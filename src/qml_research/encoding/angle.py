"""Angle Encoding: encodes N features into N qubits via RX/RY/RZ rotations."""

from __future__ import annotations

import numpy as np
import pennylane as qml

from .base import BaseEncoding


class AngleEncoding(BaseEncoding):
    """Encodes x[i] as a single-qubit rotation on qubit i: R(x[i])|0>.

    One feature per qubit. Requires exactly n_qubits features.
    """

    VALID_ROTATIONS = ("X", "Y", "Z")

    def __init__(self, n_qubits: int, rotation: str = "Y"):
        super().__init__(n_qubits)
        if rotation not in self.VALID_ROTATIONS:
            raise ValueError(f"rotation must be one of {self.VALID_ROTATIONS}")
        self.rotation = rotation

    def circuit(self, x: np.ndarray) -> None:
        qml.AngleEmbedding(x, wires=range(self.n_qubits), rotation=self.rotation)

    @property
    def n_input_features(self) -> int:
        return self.n_qubits
