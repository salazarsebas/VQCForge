"""Fidelity Quantum Kernel: k(x, x') = |<0|U(x)^dag U(x')|0>|^2.

Positive semi-definite by construction under noiseless simulation.
Includes KTA alignment and SVM fitting utilities.
"""

from __future__ import annotations

import numpy as np
import pennylane as qml
from sklearn.svm import SVC

from ..encoding.base import BaseEncoding
from ..utils.device_config import make_device


class FidelityKernel:
    """Quantum kernel based on state fidelity.

    Computes k(x, x') = |<0|U(x)^dag U(x')|0>|^2 where U(x) is the feature map.
    Guaranteed positive semi-definite under noiseless simulation.

    Args:
        encoding: Data encoding strategy (defines U(x)).
        n_qubits: Number of qubits.
        device: PennyLane device. Defaults to default.qubit if None.
    """

    def __init__(
        self,
        encoding: BaseEncoding,
        n_qubits: int,
        device: qml.Device | None = None,
    ):
        self.encoding = encoding
        self.n_qubits = n_qubits
        self.device = device or make_device(backend="default.qubit", n_qubits=n_qubits)
        self._kernel_circuit = self._build_circuit()

    def _build_circuit(self):
        encoding = self.encoding

        @qml.qnode(self.device)
        def circuit(x1, x2):
            encoding.circuit(x1)
            qml.adjoint(encoding.circuit)(x2)
            return qml.probs(wires=range(self.n_qubits))

        return circuit

    def __call__(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """Evaluates k(x1, x2) = probability of measuring |0...0>."""
        probs = self._kernel_circuit(x1, x2)
        return float(probs[0])

    def matrix(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """Kernel matrix K[i,j] = k(X1[i], X2[j])."""
        return qml.kernels.kernel_matrix(X1, X2, self)

    def gram_matrix(self, X: np.ndarray) -> np.ndarray:
        """Gram matrix K[i,j] = k(x_i, x_j)."""
        return qml.kernels.square_kernel_matrix(X, self, assume_normalized_kernel=True)

    def target_alignment(self, X: np.ndarray, y: np.ndarray) -> float:
        """Kernel-target alignment (KTA): measures alignment of K with the ideal label matrix yy^T.

        Higher values indicate better class separation. Range approximately [-1, 1].
        """
        return float(qml.kernels.target_alignment(X, y, self, rescale_class_labels=True))

    def polarity(self, X: np.ndarray, y: np.ndarray) -> float:
        """Kernel polarity: unnormalized version of KTA."""
        return float(qml.kernels.polarity(X, y, self, rescale_class_labels=True))

    def build_svm(self, C: float = 1.0) -> SVC:
        """Returns an SVC with kernel='precomputed' ready to use with gram_matrix."""
        return SVC(kernel="precomputed", C=C, probability=True)

    def fit_svm(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        C: float = 1.0,
    ) -> tuple[SVC, np.ndarray]:
        """Trains an SVM with this kernel. Returns (svm, K_train)."""
        K_train = self.gram_matrix(X_train)
        svm = self.build_svm(C=C)
        svm.fit(K_train, y_train)
        return svm, K_train

    def predict_svm(
        self,
        svm: SVC,
        X_test: np.ndarray,
        X_train: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predicts with the SVM. Returns (classes, probabilities)."""
        K_test = self.matrix(X_test, X_train)
        return svm.predict(K_test), svm.predict_proba(K_test)
