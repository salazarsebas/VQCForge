"""VQCClassifier - assembles an encoding, ansatz, and QNode into a classifier.

The circuit uses diff_method="parameter-shift" for exact gradient computation
with 2 evaluations per parameter, independent of circuit depth.
"""

from __future__ import annotations

import numpy as np
import pennylane as qml

from ..ansatz.base import BaseAnsatz
from ..encoding.base import BaseEncoding

_OBSERVABLE_MAP = {
    "PauliZ": qml.PauliZ,
    "PauliX": qml.PauliX,
    "PauliY": qml.PauliY,
}


class VQCClassifier:
    """Variational Quantum Classifier.

    Assembles a data encoding strategy, a variational ansatz, and a measurement
    into a single differentiable QNode using the parameter-shift rule.

    Args:
        encoding: Data encoding strategy.
        ansatz: Variational ansatz.
        n_qubits: Number of qubits.
        n_classes: Number of output classes (2 for binary classification).
        device: PennyLane device.
        measurement: Output type - "expval" or "probs".
        observable: Pauli observable for expval measurement - "PauliZ", "PauliX", or "PauliY".
        measurement_wires: Qubits to measure. Defaults to [0] for binary or
                           [0, ..., ceil(log2(n_classes))-1] for multi-class.
    """

    def __init__(
        self,
        encoding: BaseEncoding,
        ansatz: BaseAnsatz,
        n_qubits: int,
        n_classes: int,
        device: qml.Device,
        measurement: str = "expval",
        observable: str = "PauliZ",
        measurement_wires: list[int] | None = None,
    ):
        self.encoding = encoding
        self.ansatz = ansatz
        self.n_qubits = n_qubits
        self.n_classes = n_classes
        self.device = device
        self.measurement = measurement
        self.observable = observable

        if measurement_wires is None:
            self.measurement_wires = [0] if n_classes == 2 else list(range(n_classes - 1))
        else:
            self.measurement_wires = measurement_wires

        self._circuit = self._build_circuit()

    def _build_circuit(self):
        obs_cls = _OBSERVABLE_MAP.get(self.observable, qml.PauliZ)
        measurement = self.measurement
        measurement_wires = self.measurement_wires
        encoding = self.encoding
        ansatz = self.ansatz

        @qml.qnode(self.device, diff_method="parameter-shift")
        def circuit(x, params):
            encoding.circuit(x)
            ansatz.circuit(params)
            if measurement == "expval":
                return [qml.expval(obs_cls(w)) for w in measurement_wires]
            else:
                return qml.probs(wires=range(ansatz.n_qubits))

        return circuit

    def forward(self, x: np.ndarray, params: np.ndarray) -> np.ndarray:
        """Evaluates the circuit on a single sample."""
        result = self._circuit(x, params)
        if isinstance(result, (list, tuple)):
            return np.array([float(r) for r in result])
        return np.array(result)

    def predict_proba(self, X: np.ndarray, params: np.ndarray) -> np.ndarray:
        """Returns class probabilities for each sample in X.

        For expval: converts expectation value in [-1, 1] to probability in [0, 1].
        For probs: returns measurement probabilities directly.
        """
        results = []
        for x in X:
            out = self.forward(x, params)
            if self.measurement == "expval":
                prob_class1 = (1 - out[0]) / 2  # expval in [-1,1] -> prob in [0,1]
                proba = np.array([1 - prob_class1, prob_class1])
            else:
                proba = out[:self.n_classes]
                proba = proba / (proba.sum() + 1e-10)
            results.append(proba)
        return np.array(results)

    def predict(self, X: np.ndarray, params: np.ndarray) -> np.ndarray:
        """Returns the predicted class label for each sample in X."""
        probas = self.predict_proba(X, params)
        return probas.argmax(axis=1)

    @property
    def param_shape(self) -> tuple[int, ...]:
        return self.ansatz.param_shape

    def init_params(self, seed: int = 42) -> np.ndarray:
        return self.ansatz.init_params(seed=seed)

    def draw(self, x_sample: np.ndarray | None = None) -> str:
        """Returns an ASCII diagram of the circuit via qml.draw."""
        if x_sample is None:
            x_sample = np.zeros(self.encoding.n_input_features)
        params_sample = self.init_params(seed=0)
        return qml.draw(self._circuit)(x_sample, params_sample)
