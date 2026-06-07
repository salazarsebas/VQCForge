"""Projected Quantum Kernel (Huang et al., Nature Communications 2021).

k(x, x') = exp(-gamma * ||f(x) - f(x')||^2)
where f(x) = [<X_i>, <Y_i>, <Z_i>] for each qubit i.

Advantages over the fidelity kernel:
- Uses local observables, which are less susceptible to barren plateaus.
- Gram matrix computation is O(n) circuit calls via feature_matrix precomputation.
- Feature vectors are interpretable as classical projections of the quantum state.
"""

from __future__ import annotations

import numpy as np
import pennylane as qml
from sklearn.svm import SVC

from ..encoding.base import BaseEncoding
from ..utils.device_config import make_device

_PAULI_OPS = {
    "X": qml.PauliX,
    "Y": qml.PauliY,
    "Z": qml.PauliZ,
}


class ProjectedQuantumKernel:
    """Projected quantum kernel based on local Pauli expectation values.

    Projects the quantum state to a classical feature vector via local Pauli
    measurements, then applies an RBF kernel over those vectors.

    Args:
        encoding: Data encoding strategy (defines U(x)).
        n_qubits: Number of qubits.
        device: PennyLane device. Defaults to default.qubit if None.
        gamma: RBF bandwidth. Defaults to 1 / feature_dim.
        observables: Pauli operators to measure per qubit ("X", "Y", "Z").
    """

    def __init__(
        self,
        encoding: BaseEncoding,
        n_qubits: int,
        device: qml.Device | None = None,
        gamma: float | None = None,
        observables: list[str] | None = None,
    ):
        self.encoding = encoding
        self.n_qubits = n_qubits
        self.device = device or make_device(backend="default.qubit", n_qubits=n_qubits)
        self.observables = observables or ["X", "Y", "Z"]
        self._feature_dim = n_qubits * len(self.observables)
        self.gamma = gamma if gamma is not None else 1.0 / self._feature_dim
        self._feature_circuit = self._build_feature_circuit()

    def _build_feature_circuit(self):
        encoding = self.encoding
        obs_list = [_PAULI_OPS[p] for p in self.observables]

        @qml.qnode(self.device)
        def circuit(x):
            encoding.circuit(x)
            return [qml.expval(op(i)) for i in range(self.n_qubits) for op in obs_list]

        return circuit

    def feature_vector(self, x: np.ndarray) -> np.ndarray:
        """Computes f(x) ∈ R^(n_qubits × |observables|)."""
        result = self._feature_circuit(x)
        if isinstance(result, (list, tuple)):
            return np.array([float(r) for r in result])
        return np.array(result).flatten()

    def feature_matrix(self, X: np.ndarray) -> np.ndarray:
        """Computes F[i] = f(X[i]) for the full dataset. Shape: (n, feature_dim)."""
        return np.array([self.feature_vector(x) for x in X])

    def __call__(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """Evaluates k(x1, x2) = exp(-gamma * ||f(x1) - f(x2)||^2)."""
        f1 = self.feature_vector(x1)
        f2 = self.feature_vector(x2)
        return float(np.exp(-self.gamma * np.sum((f1 - f2) ** 2)))

    def gram_matrix(self, X: np.ndarray) -> np.ndarray:
        """Efficient Gram matrix: computes all f(x) in a single pass."""
        F = self.feature_matrix(X)
        # Compute ||f_i - f_j||² in vectorized form
        sq_dists = np.sum((F[:, None, :] - F[None, :, :]) ** 2, axis=-1)
        return np.exp(-self.gamma * sq_dists)

    def matrix(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """Kernel matrix K[i,j] = k(X1[i], X2[j]) for two distinct sets."""
        F1 = self.feature_matrix(X1)
        F2 = self.feature_matrix(X2)
        sq_dists = np.sum((F1[:, None, :] - F2[None, :, :]) ** 2, axis=-1)
        return np.exp(-self.gamma * sq_dists)

    def target_alignment(self, X: np.ndarray, y: np.ndarray) -> float:
        """KTA using the precomputed Gram matrix."""
        K = self.gram_matrix(X)
        y_f = y.astype(float)
        y_c = y_f - y_f.mean()
        T = np.outer(y_c, y_c)
        kta = np.sum(K * T) / (np.linalg.norm(K, "fro") * np.linalg.norm(T, "fro") + 1e-10)
        return float(kta)

    def fit_svm(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        C: float = 1.0,
    ) -> tuple[SVC, np.ndarray]:
        """Trains an SVM with this kernel. Returns (svm, K_train)."""
        K_train = self.gram_matrix(X_train)
        svm = SVC(kernel="precomputed", C=C, probability=True)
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

    @property
    def feature_dim(self) -> int:
        return self._feature_dim
