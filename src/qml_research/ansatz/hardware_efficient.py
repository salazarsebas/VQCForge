"""Hardware-Efficient Ansatz - low circuit depth for near-term hardware."""

from __future__ import annotations

import numpy as np
import pennylane as qml

from .base import BaseAnsatz


class HardwareEfficientAnsatz(BaseAnsatz):
    """Hardware-efficient ansatz: RY/RZ rotations with linear CNOT entanglement.

    Minimizes two-qubit gate count, suitable for quantum hardware with limited connectivity.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int,
        rotation_gates: list[str] | None = None,
        entanglement: str = "linear",
    ):
        super().__init__(n_qubits, n_layers)
        self.rotation_gates = rotation_gates or ["RY", "RZ"]
        self.entanglement = entanglement

    def circuit(self, params: np.ndarray) -> None:
        for layer in range(self.n_layers):
            for r, gate_name in enumerate(self.rotation_gates):
                gate = getattr(qml, gate_name)
                for i in range(self.n_qubits):
                    gate(params[layer, i, r], wires=i)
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
    def param_shape(self) -> tuple[int, int, int]:
        return (self.n_layers, self.n_qubits, len(self.rotation_gates))
