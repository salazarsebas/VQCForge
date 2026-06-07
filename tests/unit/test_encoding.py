"""Unit tests for data encoding strategies."""

import numpy as np
import pennylane as qml
import pytest

from qml_research.encoding import AmplitudeEncoding, AngleEncoding, IQPEncoding, TrainableEncoding
from qml_research.utils.device_config import make_device


def make_state_circuit(encoding, device):
    @qml.qnode(device)
    def circuit(x, params=None):
        if params is not None:
            encoding.circuit(x, params)
        else:
            encoding.circuit(x)
        return qml.state()
    return circuit


class TestAngleEncoding:
    def test_n_input_features(self):
        enc = AngleEncoding(n_qubits=4)
        assert enc.n_input_features == 4

    def test_invalid_rotation(self):
        with pytest.raises(ValueError):
            AngleEncoding(n_qubits=4, rotation="RY")

    def test_state_norm(self, small_device, angle_encoding_4q):
        circuit = make_state_circuit(angle_encoding_4q, small_device)
        x = np.array([0.1, 0.2, 0.3, 0.4])
        state = circuit(x)
        assert abs(np.linalg.norm(state) - 1.0) < 1e-6

    def test_reproducible(self, small_device, angle_encoding_4q):
        circuit = make_state_circuit(angle_encoding_4q, small_device)
        x = np.array([0.5, 1.0, 1.5, 2.0])
        s1 = circuit(x)
        s2 = circuit(x)
        np.testing.assert_allclose(s1, s2, atol=1e-10)


class TestAmplitudeEncoding:
    def test_n_input_features(self):
        enc = AmplitudeEncoding(n_qubits=4)
        assert enc.n_input_features == 16  # 2^4

    def test_normalizes_input(self):
        dev = make_device(backend="default.qubit", n_qubits=2, seed=0)
        enc = AmplitudeEncoding(n_qubits=2, normalize=True)

        @qml.qnode(dev)
        def circuit(x):
            enc.circuit(x)
            return qml.state()

        x_unnorm = np.array([3.0, 4.0, 0.0, 0.0])
        state = circuit(x_unnorm)
        assert abs(np.linalg.norm(state) - 1.0) < 1e-6

    def test_state_norm(self):
        dev = make_device(backend="default.qubit", n_qubits=3, seed=0)
        enc = AmplitudeEncoding(n_qubits=3, normalize=True)

        @qml.qnode(dev)
        def circuit(x):
            enc.circuit(x)
            return qml.state()

        x = np.random.RandomState(0).randn(8)
        state = circuit(x)
        assert abs(np.linalg.norm(state) - 1.0) < 1e-6


class TestIQPEncoding:
    def test_n_input_features(self):
        enc = IQPEncoding(n_qubits=4)
        assert enc.n_input_features == 4

    def test_state_norm(self, small_device):
        dev = make_device(backend="default.qubit", n_qubits=4, seed=0)
        enc = IQPEncoding(n_qubits=4, n_layers=2)

        @qml.qnode(dev)
        def circuit(x):
            enc.circuit(x)
            return qml.state()

        x = np.array([0.3, 0.6, 0.9, 1.2])
        state = circuit(x)
        assert abs(np.linalg.norm(state) - 1.0) < 1e-6


class TestTrainableEncoding:
    def test_param_shape(self):
        enc = TrainableEncoding(n_qubits=4, n_layers=3)
        assert enc.param_shape == (3, 4)

    def test_has_trainable_params(self):
        enc = TrainableEncoding(n_qubits=4, n_layers=2)
        assert enc.has_trainable_params is True

    def test_init_params_shape(self):
        enc = TrainableEncoding(n_qubits=4, n_layers=3)
        params = enc.init_params(seed=0)
        assert params.shape == (3, 4)

    def test_state_norm(self):
        dev = make_device(backend="default.qubit", n_qubits=4, seed=0)
        enc = TrainableEncoding(n_qubits=4, n_layers=2)

        @qml.qnode(dev)
        def circuit(x, params):
            enc.circuit(x, params)
            return qml.state()

        x = np.array([0.1, 0.2, 0.3, 0.4])
        params = enc.init_params(seed=42)
        state = circuit(x, params)
        assert abs(np.linalg.norm(state) - 1.0) < 1e-6
