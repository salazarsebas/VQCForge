"""Base class for data encoding strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseEncoding(ABC):
    def __init__(self, n_qubits: int):
        self.n_qubits = n_qubits

    @abstractmethod
    def circuit(self, x: np.ndarray) -> None:
        """Applies encoding gates to the active device context. Returns None."""

    @property
    def n_input_features(self) -> int:
        """Number of input features consumed by this encoding."""
        return self.n_qubits

    @property
    def has_trainable_params(self) -> bool:
        return False
