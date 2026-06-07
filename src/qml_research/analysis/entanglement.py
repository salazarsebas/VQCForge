"""Entanglement capacity of parameterized quantum circuits.

Measures entanglement using the Meyer-Wallach measure Q, which quantifies
the average linear entropy of each qubit's reduced density matrix.

Reference: Sim et al., "Expressibility and entangling capability of parameterized
quantum circuits for hybrid quantum-classical algorithms",
Advanced Quantum Technologies 2(12), 2019.
Original measure: Meyer & Wallach, J. Math. Phys. 43, 2002.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pennylane as qml

from ..ansatz.base import BaseAnsatz
from ..encoding.base import BaseEncoding
from ..utils.device_config import make_device


@dataclass
class EntanglementResult:
    """Result of a Meyer-Wallach entanglement measurement."""
    key: int | float       # n_qubits or depth value
    mw_score: float        # Meyer-Wallach Q in [0, 1]; 0 = separable, 1 = max entangled
    std_err: float         # standard error over random initializations
    samples: np.ndarray    # individual Q values per random initialization


def _linear_entropy_qubit_k(state_vec: np.ndarray, n_qubits: int, k: int) -> float:
    """Linear entropy of qubit k's reduced state: S_L(rho_k) = 1 - Tr(rho_k^2).

    Computes the partial trace by reshaping the statevector into a tensor,
    swapping qubit k to the first axis, and contracting over all others.
    """
    state = state_vec.reshape([2] * n_qubits)
    axes = list(range(n_qubits))
    axes[0], axes[k] = axes[k], axes[0]
    state = np.transpose(state, axes).reshape(2, -1)
    rho_k = state @ state.conj().T
    tr_rho2 = float(np.real(np.trace(rho_k @ rho_k)))
    return 1.0 - tr_rho2


def _meyer_wallach_single(state_vec: np.ndarray, n_qubits: int) -> float:
    """Meyer-Wallach Q for a single pure state.

    Q(psi) = (2/n) * sum_{k=0}^{n-1} S_L(rho_k)

    Q = 0: fully separable state; Q = 1: maximally entangled state.
    """
    total = sum(_linear_entropy_qubit_k(state_vec, n_qubits, k) for k in range(n_qubits))
    return float(2.0 * total / n_qubits)


def _make_state_circuit(
    encoding: BaseEncoding, ansatz: BaseAnsatz, device: qml.Device
) -> Callable[..., Any]:
    """Builds a QNode that returns the full statevector."""
    @qml.qnode(device)
    def circuit(x, params):
        encoding.circuit(x)
        ansatz.circuit(params)
        return qml.state()
    return circuit


class EntanglementAnalyzer:
    """Measures entanglement capacity of PQCs via the Meyer-Wallach measure.

    The Meyer-Wallach (MW) score Q is averaged over random parameter
    initializations. A high average Q means the circuit generically produces
    highly entangled states; a low Q means the circuit tends to produce
    near-separable states.

    Args:
        n_samples: Number of random parameter initializations per measurement.
        seed: Random seed for reproducibility.
    """

    def __init__(self, n_samples: int = 200, seed: int = 42):
        self.n_samples = n_samples
        self.seed = seed

    def _compute(
        self,
        state_circuit: Callable[..., Any],
        param_shape: tuple,
        n_qubits: int,
        n_features: int,
        rng: np.random.Generator,
    ) -> EntanglementResult:
        """Core computation: samples Q over random initializations."""
        q_values = np.empty(self.n_samples)
        for i in range(self.n_samples):
            x = rng.uniform(-np.pi, np.pi, n_features)
            params = rng.uniform(0, 2 * np.pi, param_shape)
            state = np.array(state_circuit(x, params))
            q_values[i] = _meyer_wallach_single(state, n_qubits)

        return EntanglementResult(
            key=0,
            mw_score=float(np.mean(q_values)),
            std_err=float(np.std(q_values) / np.sqrt(self.n_samples)),
            samples=q_values,
        )

    def measure(
        self,
        ansatz_factory,
        encoding_factory,
        n_qubits: int,
        depth: int,
        verbose: bool = True,
    ) -> EntanglementResult:
        """Measures entanglement capacity for a single (n_qubits, depth) configuration."""
        rng = np.random.default_rng(self.seed)
        dev = make_device(backend="default.qubit", n_qubits=n_qubits, seed=self.seed)
        enc = encoding_factory(n_qubits)
        ans = ansatz_factory(n_qubits, depth)
        circuit = _make_state_circuit(enc, ans, dev)

        result = self._compute(circuit, ans.param_shape, n_qubits, enc.n_input_features, rng)
        result.key = depth
        if verbose:
            print(f"  n={n_qubits}, depth={depth}: Q={result.mw_score:.4f} ± {result.std_err:.4f}")
        return result

    def entanglement_vs_depth(
        self,
        ansatz_factory,
        encoding_factory,
        n_qubits: int,
        depths: list[int],
        verbose: bool = True,
    ) -> dict[int, EntanglementResult]:
        """Meyer-Wallach Q as a function of circuit depth.

        Args:
            n_qubits: Fixed number of qubits.
            depths: List of n_layers values to scan.
        """
        rng = np.random.default_rng(self.seed)
        dev = make_device(backend="default.qubit", n_qubits=n_qubits, seed=self.seed)
        enc = encoding_factory(n_qubits)
        results: dict[int, EntanglementResult] = {}

        for d in depths:
            ans = ansatz_factory(n_qubits, d)
            circuit = _make_state_circuit(enc, ans, dev)
            result = self._compute(circuit, ans.param_shape, n_qubits, enc.n_input_features, rng)
            result.key = d
            results[d] = result
            if verbose:
                print(f"  depth={d}: Q={result.mw_score:.4f} ± {result.std_err:.4f}")

        return results

    def entanglement_vs_width(
        self,
        ansatz_factory,
        encoding_factory,
        widths: list[int],
        depth: int = 2,
        verbose: bool = True,
    ) -> dict[int, EntanglementResult]:
        """Meyer-Wallach Q as a function of circuit width (n_qubits).

        Args:
            widths: List of n_qubits values to scan.
            depth: Fixed circuit depth.
        """
        rng = np.random.default_rng(self.seed)
        results: dict[int, EntanglementResult] = {}

        for n in widths:
            dev = make_device(backend="default.qubit", n_qubits=n, seed=self.seed)
            enc = encoding_factory(n)
            ans = ansatz_factory(n, depth)
            circuit = _make_state_circuit(enc, ans, dev)
            result = self._compute(circuit, ans.param_shape, n, enc.n_input_features, rng)
            result.key = n
            results[n] = result
            if verbose:
                print(f"  n={n}: Q={result.mw_score:.4f} ± {result.std_err:.4f}")

        return results

    def compare_ansatze(
        self,
        ansatz_factories: dict[str, Callable[..., Any]],
        encoding_factory,
        n_qubits: int,
        depths: list[int],
        verbose: bool = True,
    ) -> dict[str, dict[int, EntanglementResult]]:
        """Compares entanglement capacity across multiple ansatz architectures."""
        all_results: dict[str, dict[int, EntanglementResult]] = {}
        for name, factory in ansatz_factories.items():
            if verbose:
                print(f"{name}:")
            all_results[name] = self.entanglement_vs_depth(
                factory, encoding_factory, n_qubits, depths, verbose
            )
        return all_results
