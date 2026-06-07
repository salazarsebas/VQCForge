"""Fixtures compartidos para todos los tests."""

import numpy as np
import pytest

from qml_research.ansatz.hardware_efficient import HardwareEfficientAnsatz
from qml_research.ansatz.strongly_entangling import StronglyEntanglingAnsatz
from qml_research.data.datasets import DatasetLoader
from qml_research.encoding.amplitude import AmplitudeEncoding
from qml_research.encoding.angle import AngleEncoding
from qml_research.utils.device_config import make_device


@pytest.fixture(scope="session")
def small_device():
    return make_device(backend="default.qubit", n_qubits=4, seed=42)


@pytest.fixture(scope="session")
def tiny_iris():
    loader = DatasetLoader(random_state=42)
    return loader.load("iris", n_samples=40, binary=True, normalize=True)


@pytest.fixture
def angle_encoding_4q():
    return AngleEncoding(n_qubits=4, rotation="Y")


@pytest.fixture
def amplitude_encoding_4q():
    return AmplitudeEncoding(n_qubits=4, normalize=True)


@pytest.fixture
def sea_ansatz_4q_2l():
    return StronglyEntanglingAnsatz(n_qubits=4, n_layers=2)


@pytest.fixture
def hea_ansatz_4q_2l():
    return HardwareEfficientAnsatz(n_qubits=4, n_layers=2)


@pytest.fixture
def rng():
    return np.random.default_rng(42)
