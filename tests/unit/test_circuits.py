"""Tests unitarios para VQCClassifier y QuantumKernelCircuit."""

import numpy as np
import pytest

from qml_research.circuits.kernel import QuantumKernelCircuit
from qml_research.circuits.vqc import VQCClassifier


@pytest.fixture
def vqc_4q(small_device, angle_encoding_4q, sea_ansatz_4q_2l):
    return VQCClassifier(
        encoding=angle_encoding_4q,
        ansatz=sea_ansatz_4q_2l,
        n_qubits=4,
        n_classes=2,
        device=small_device,
        measurement="expval",
        observable="PauliZ",
    )


class TestVQCClassifier:
    def test_forward_output_shape(self, vqc_4q):
        x = np.array([0.1, 0.2, 0.3, 0.4])
        params = vqc_4q.init_params(seed=0)
        out = vqc_4q.forward(x, params)
        assert out.shape == (1,)

    def test_expval_in_range(self, vqc_4q):
        x = np.array([0.1, 0.2, 0.3, 0.4])
        params = vqc_4q.init_params(seed=0)
        out = vqc_4q.forward(x, params)
        assert -1.0 <= float(out[0]) <= 1.0

    def test_predict_proba_sums_to_one(self, vqc_4q):
        X = np.random.RandomState(0).uniform(-np.pi, np.pi, (5, 4))
        params = vqc_4q.init_params(seed=0)
        probas = vqc_4q.predict_proba(X, params)
        np.testing.assert_allclose(probas.sum(axis=1), np.ones(5), atol=1e-6)

    def test_predict_in_valid_classes(self, vqc_4q):
        X = np.random.RandomState(1).uniform(-np.pi, np.pi, (5, 4))
        params = vqc_4q.init_params(seed=1)
        preds = vqc_4q.predict(X, params)
        assert set(preds).issubset({0, 1})

    def test_param_shape(self, vqc_4q):
        assert vqc_4q.param_shape == (2, 4, 3)

    def test_reproducible(self, vqc_4q):
        x = np.array([0.5, 1.0, 1.5, 2.0])
        params = vqc_4q.init_params(seed=42)
        out1 = vqc_4q.forward(x, params)
        out2 = vqc_4q.forward(x, params)
        np.testing.assert_allclose(out1, out2, atol=1e-10)


class TestQuantumKernelCircuit:
    @pytest.fixture
    def kernel_circuit(self, small_device, angle_encoding_4q):
        return QuantumKernelCircuit(
            encoding=angle_encoding_4q,
            n_qubits=4,
            device=small_device,
        )

    def test_self_kernel_is_one(self, kernel_circuit):
        x = np.array([0.3, 0.6, 0.9, 1.2])
        k = kernel_circuit.kernel_fn(x, x)
        assert abs(k - 1.0) < 1e-6

    def test_kernel_symmetry(self, kernel_circuit):
        x1 = np.array([0.1, 0.2, 0.3, 0.4])
        x2 = np.array([0.5, 0.6, 0.7, 0.8])
        k12 = kernel_circuit.kernel_fn(x1, x2)
        k21 = kernel_circuit.kernel_fn(x2, x1)
        assert abs(k12 - k21) < 1e-6

    def test_kernel_value_in_range(self, kernel_circuit):
        x1 = np.array([0.1, 0.2, 0.3, 0.4])
        x2 = np.array([0.9, 0.8, 0.7, 0.6])
        k = kernel_circuit.kernel_fn(x1, x2)
        assert 0.0 <= k <= 1.0 + 1e-6

    def test_gram_matrix_diagonal(self, kernel_circuit):
        X = np.random.RandomState(0).uniform(-np.pi, np.pi, (3, 4))
        K = kernel_circuit.gram_matrix(X)
        np.testing.assert_allclose(np.diag(K), np.ones(3), atol=1e-5)

    def test_gram_matrix_symmetry(self, kernel_circuit):
        X = np.random.RandomState(1).uniform(-np.pi, np.pi, (3, 4))
        K = kernel_circuit.gram_matrix(X)
        np.testing.assert_allclose(K, K.T, atol=1e-6)
