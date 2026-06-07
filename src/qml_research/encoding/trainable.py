"""Trainable Encoding (Data Re-uploading): encoding interleaved with trainable parameters."""

from __future__ import annotations

import numpy as np
import pennylane as qml

from .base import BaseEncoding


class TrainableEncoding(BaseEncoding):
    """Data re-uploading encoding: alternates encoding layers with trainable rotations.

    Each layer applies R(x[i] * params[l, i]) on each qubit, followed by entanglement.
    The trainable weights allow the circuit to learn how to encode the data.

    Note: circuit(x, params) takes two arguments, unlike other encodings.

    Reference: Perez-Salinas et al., Quantum 2020.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        encoding_rotation: str = "RY",
        entanglement: str = "linear",
    ):
        super().__init__(n_qubits)
        self.n_layers = n_layers
        self.encoding_rotation = encoding_rotation
        self.entanglement = entanglement

    def circuit(self, x: np.ndarray, params: np.ndarray) -> None:  # type: ignore[override]
        """Applies the trainable encoding.

        Args:
            x: Input features, shape (n_qubits,).
            params: Trainable weights, shape (n_layers, n_qubits).
        """
        gate = getattr(qml, self.encoding_rotation)
        for layer in range(self.n_layers):
            for i in range(self.n_qubits):
                gate(x[i] * params[layer, i], wires=i)
            self._entangle()

    def _entangle(self) -> None:
        if self.entanglement == "linear":
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        elif self.entanglement == "circular":
            for i in range(self.n_qubits):
                qml.CNOT(wires=[i, (i + 1) % self.n_qubits])
        elif self.entanglement == "all":
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CNOT(wires=[i, j])

    @property
    def param_shape(self) -> tuple[int, int]:
        return (self.n_layers, self.n_qubits)

    @property
    def has_trainable_params(self) -> bool:
        return True

    def init_params(self, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.uniform(0, 2 * np.pi, self.param_shape)
