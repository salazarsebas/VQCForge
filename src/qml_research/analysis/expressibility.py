"""Expressibility of parameterized quantum circuits.

Measures how uniformly a PQC samples the Hilbert space by comparing its
fidelity distribution to the Haar measure via KL divergence.

Reference: Sim et al., "Expressibility and entangling capability of parameterized
quantum circuits for hybrid quantum-classical algorithms",
Advanced Quantum Technologies 2(12), 2019.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pennylane as qml
from scipy.stats import entropy as kl_divergence

from ..ansatz.base import BaseAnsatz
from ..encoding.base import BaseEncoding
from ..utils.device_config import make_device


@dataclass
class ExpressibilityResult:
    """Result of an expressibility measurement."""
    key: int | float           # n_qubits or depth value
    kl_divergence: float       # KL(P_PQC || P_Haar) - lower means more expressive
    fidelities: np.ndarray     # raw fidelity samples, shape (n_samples,)
    p_pqc: np.ndarray          # normalized PQC fidelity histogram
    p_haar: np.ndarray         # Haar measure bin probabilities (analytical)
    bin_edges: np.ndarray      # histogram bin edges


def _haar_bin_probs(n_qubits: int, bin_edges: np.ndarray) -> np.ndarray:
    """Computes Haar measure bin probabilities analytically.

    For the 2-design Haar measure over n-qubit states:
        P_Haar(F) = (N-1)(1-F)^(N-2)  where N = 2^n

    The bin probability for [a, b] is the integral:
        integral_a^b P_Haar(F) dF = (1-a)^(N-1) - (1-b)^(N-1)
    """
    N = 2**n_qubits
    p = (1 - bin_edges[:-1]) ** (N - 1) - (1 - bin_edges[1:]) ** (N - 1)
    p = np.maximum(p, 1e-12)
    return p / p.sum()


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


class ExpressibilityAnalyzer:
    """Measures expressibility of PQCs via KL divergence to the Haar measure.

    Expressibility is quantified as KL(P_PQC || P_Haar), where P_PQC is the
    empirical fidelity distribution obtained from random parameter pairs and
    P_Haar is the analytical distribution under the Haar measure.

    A lower KL divergence means the circuit can approximate more states in
    the Hilbert space (more expressive). A value near 0 indicates Haar-random
    coverage; very high values indicate a concentrated, unexpressive circuit.

    Args:
        n_samples: Number of random parameter pairs per measurement.
        n_bins: Number of histogram bins over [0, 1].
        seed: Random seed for reproducibility.
    """

    def __init__(self, n_samples: int = 1000, n_bins: int = 75, seed: int = 42):
        self.n_samples = n_samples
        self.n_bins = n_bins
        self.seed = seed

    def _compute(
        self,
        state_circuit: Callable[..., Any],
        param_shape: tuple,
        n_qubits: int,
        n_features: int,
        rng: np.random.Generator,
    ) -> ExpressibilityResult:
        """Core computation: samples fidelities and computes KL divergence."""
        fidelities = np.empty(self.n_samples)
        for i in range(self.n_samples):
            x1 = rng.uniform(-np.pi, np.pi, n_features)
            x2 = rng.uniform(-np.pi, np.pi, n_features)
            p1 = rng.uniform(0, 2 * np.pi, param_shape)
            p2 = rng.uniform(0, 2 * np.pi, param_shape)
            state1 = np.array(state_circuit(x1, p1))
            state2 = np.array(state_circuit(x2, p2))
            fidelities[i] = float(abs(np.dot(state1.conj(), state2)) ** 2)

        bin_edges = np.linspace(0, 1, self.n_bins + 1)
        counts, _ = np.histogram(fidelities, bins=bin_edges)
        p_pqc = counts.astype(float)
        p_pqc = np.maximum(p_pqc, 1e-12)
        p_pqc = p_pqc / p_pqc.sum()

        p_haar = _haar_bin_probs(n_qubits, bin_edges)
        kl = float(kl_divergence(p_pqc, p_haar))

        return ExpressibilityResult(
            key=0,
            kl_divergence=kl,
            fidelities=fidelities,
            p_pqc=p_pqc,
            p_haar=p_haar,
            bin_edges=bin_edges,
        )

    def measure(
        self,
        ansatz_factory,      # Callable(n_qubits, depth) -> BaseAnsatz
        encoding_factory,    # Callable(n_qubits) -> BaseEncoding
        n_qubits: int,
        depth: int,
        verbose: bool = True,
    ) -> ExpressibilityResult:
        """Measures expressibility for a single (n_qubits, depth) configuration."""
        rng = np.random.default_rng(self.seed)
        dev = make_device(backend="default.qubit", n_qubits=n_qubits, seed=self.seed)
        enc = encoding_factory(n_qubits)
        ans = ansatz_factory(n_qubits, depth)
        circuit = _make_state_circuit(enc, ans, dev)

        result = self._compute(circuit, ans.param_shape, n_qubits, enc.n_input_features, rng)
        result.key = depth
        if verbose:
            print(f"  n={n_qubits}, depth={depth}: KL={result.kl_divergence:.4f}")
        return result

    def expressibility_vs_depth(
        self,
        ansatz_factory,
        encoding_factory,
        n_qubits: int,
        depths: list[int],
        verbose: bool = True,
    ) -> dict[int, ExpressibilityResult]:
        """Expressibility KL divergence as a function of circuit depth.

        Args:
            n_qubits: Fixed number of qubits.
            depths: List of n_layers values to scan.
        """
        rng = np.random.default_rng(self.seed)
        dev = make_device(backend="default.qubit", n_qubits=n_qubits, seed=self.seed)
        enc = encoding_factory(n_qubits)
        results: dict[int, ExpressibilityResult] = {}

        for d in depths:
            ans = ansatz_factory(n_qubits, d)
            circuit = _make_state_circuit(enc, ans, dev)
            result = self._compute(circuit, ans.param_shape, n_qubits, enc.n_input_features, rng)
            result.key = d
            results[d] = result
            if verbose:
                print(f"  depth={d}: KL={result.kl_divergence:.4f}")

        return results

    def expressibility_vs_width(
        self,
        ansatz_factory,
        encoding_factory,
        widths: list[int],
        depth: int = 2,
        verbose: bool = True,
    ) -> dict[int, ExpressibilityResult]:
        """Expressibility KL divergence as a function of circuit width (n_qubits).

        Args:
            widths: List of n_qubits values to scan.
            depth: Fixed circuit depth.
        """
        rng = np.random.default_rng(self.seed)
        results: dict[int, ExpressibilityResult] = {}

        for n in widths:
            dev = make_device(backend="default.qubit", n_qubits=n, seed=self.seed)
            enc = encoding_factory(n)
            ans = ansatz_factory(n, depth)
            circuit = _make_state_circuit(enc, ans, dev)
            result = self._compute(circuit, ans.param_shape, n, enc.n_input_features, rng)
            result.key = n
            results[n] = result
            if verbose:
                print(f"  n={n}: KL={result.kl_divergence:.4f}")

        return results

    def compare_ansatze(
        self,
        ansatz_factories: dict[str, Callable[..., Any]],  # {name: factory}
        encoding_factory,
        n_qubits: int,
        depths: list[int],
        verbose: bool = True,
    ) -> dict[str, dict[int, ExpressibilityResult]]:
        """Compares expressibility across multiple ansatz architectures.

        Args:
            ansatz_factories: Dict mapping ansatz name to its factory callable.
            depths: Depth values to scan for each ansatz.

        Returns:
            Dict mapping ansatz name to its depth → ExpressibilityResult dict.
        """
        all_results: dict[str, dict[int, ExpressibilityResult]] = {}
        for name, factory in ansatz_factories.items():
            if verbose:
                print(f"{name}:")
            all_results[name] = self.expressibility_vs_depth(
                factory, encoding_factory, n_qubits, depths, verbose
            )
        return all_results
