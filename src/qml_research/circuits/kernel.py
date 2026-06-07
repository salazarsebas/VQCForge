"""QuantumKernelCircuit - kernel circuit U(x)†U(x')."""

from __future__ import annotations

import numpy as np
import pennylane as qml

from ..encoding.base import BaseEncoding


class QuantumKernelCircuit:
    """Low-level circuit for quantum kernel evaluation.

    Computes k(x, x') = |<0|U(x)^dag U(x')|0>|^2
    where U(x) is the feature map defined by the encoding.
    """

    def __init__(self, encoding: BaseEncoding, n_qubits: int, device: qml.Device):
        self.encoding = encoding
        self.n_qubits = n_qubits
        self.device = device
        self._kernel_circuit = self._build_kernel_circuit()

    def _build_kernel_circuit(self):
        encoding = self.encoding

        @qml.qnode(self.device)
        def kernel_circuit(x1, x2):
            encoding.circuit(x1)
            qml.adjoint(encoding.circuit)(x2)
            return qml.probs(wires=range(self.n_qubits))

        return kernel_circuit

    def kernel_fn(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """Evaluates k(x1, x2) = |<0|U(x1)^dag U(x2)|0>|^2."""
        probs = self._kernel_circuit(x1, x2)
        return float(probs[0])

    def kernel_matrix(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """Builds the kernel matrix between X1 and X2."""
        return qml.kernels.kernel_matrix(X1, X2, self.kernel_fn)

    def gram_matrix(self, X: np.ndarray) -> np.ndarray:
        """Gram matrix K[i,j] = k(x_i, x_j) for a set X."""
        return self.kernel_matrix(X, X)
