"""Base class for variational ansatz designs."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseAnsatz(ABC):
    def __init__(self, n_qubits: int, n_layers: int):
        self.n_qubits = n_qubits
        self.n_layers = n_layers

    @abstractmethod
    def circuit(self, params: np.ndarray) -> None:
        """Applies the ansatz gates to the active device context. Returns None."""

    @property
    @abstractmethod
    def param_shape(self) -> tuple[int, ...]:
        """Shape of the parameter array expected by circuit()."""

    @property
    def n_params(self) -> int:
        total = 1
        for d in self.param_shape:
            total *= d
        return total

    def init_params(self, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.uniform(0, 2 * np.pi, self.param_shape)
