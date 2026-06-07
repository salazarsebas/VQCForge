"""BarrenPlateauAnalyzer - gradient variance as a function of circuit width and depth.

Uses single-parameter shift (2 circuit evaluations per sample) rather than the
full Jacobian (2*n_params evaluations) for a significant speedup at large qubit counts.

Reference: McClean et al., "Barren plateaus in quantum neural network training
landscapes", Nature Communications 2018.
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
class VarianceResult:
    """Result of a single gradient variance measurement."""
    key: int | float          # n_qubits or depth value for this measurement
    variance: float
    std_err: float            # bootstrap standard error of the variance estimate
    samples: np.ndarray       # individual gradient values, shape (n_samples,)


def _make_circuit(encoding: BaseEncoding, ansatz: BaseAnsatz, n_qubits: int,
                  device: qml.Device, observable: str) -> Callable[..., Any]:
    """Builds a scalar QNode for gradient variance measurement.

    observable: "global" - PauliZ on qubit 0 (severe barren plateau)
                "local"  - average PauliZ across all qubits (polynomial decay)
    """
    if observable == "global":
        meas_op = qml.PauliZ(0)

        @qml.qnode(device)
        def circuit(x, params):
            encoding.circuit(x)
            ansatz.circuit(params)
            return qml.expval(meas_op)

    else:  # local
        coeffs = [1.0 / n_qubits] * n_qubits
        obs_list = [qml.PauliZ(i) for i in range(n_qubits)]
        H = qml.Hamiltonian(coeffs, obs_list)

        @qml.qnode(device)
        def circuit(x, params):
            encoding.circuit(x)
            ansatz.circuit(params)
            return qml.expval(H)

    return circuit


def _single_param_gradient(
    circuit_fn: Callable[..., Any],
    x: np.ndarray,
    params: np.ndarray,
    param_idx: tuple[int, ...] = (0, 0, 0),
    shift: float = np.pi / 2,
) -> float:
    """Gradient of a single parameter via the parameter-shift rule.

    Requires exactly 2 circuit evaluations regardless of total parameter count.
    """
    p_plus = params.copy()
    p_minus = params.copy()
    p_plus[param_idx]  += shift
    p_minus[param_idx] -= shift
    return (float(circuit_fn(x, p_plus)) - float(circuit_fn(x, p_minus))) / 2


def _robust_param_idx(param_shape: tuple) -> tuple[int, ...]:
    """Returns the index of a parameter guaranteed to have non-zero gradient.

    For StronglyEntanglingLayers with shape (L, n, 3):
    - Euler index 0 (phi): Rz on |0> adds only a global phase → gradient always zero.
    - Euler index 1 (theta): Ry creates superposition from |0> → non-zero gradient.
    - Euler index 2 (omega): Rz after Ry affects relative phase → non-zero gradient.
    Uses theta (index 1) as the reference parameter.
    """
    if len(param_shape) == 3 and param_shape[2] >= 3:
        return (0, 0, 1)  # (layers, qubits, 3) - theta angle (Ry), first layer, first qubit
    else:
        return tuple([0] * len(param_shape))


def _gradient_variance(
    circuit_fn: Callable[..., Any],
    param_shape: tuple,
    n_features: int,
    n_samples: int,
    param_idx: tuple[int, ...],
    rng: np.random.Generator,
) -> VarianceResult:
    """Computes Var_{theta,x}[dL/d(theta_k)] over n_samples random initializations."""
    grads = np.empty(n_samples)
    for i in range(n_samples):
        x = rng.uniform(-np.pi, np.pi, n_features)
        params = rng.uniform(0, 2 * np.pi, param_shape)
        grads[i] = _single_param_gradient(circuit_fn, x, params, param_idx)

    variance = float(np.var(grads, ddof=1))
    # Bootstrap standard error of the variance estimate
    boot = np.array([np.var(rng.choice(grads, n_samples, replace=True), ddof=1) for _ in range(200)])
    return VarianceResult(
        key=0,
        variance=variance,
        std_err=float(np.std(boot)),
        samples=grads,
    )


class BarrenPlateauAnalyzer:
    """Measures gradient variance as a function of circuit width and depth.

    Uses parameter-shift on a single parameter for efficiency: 2 circuit evaluations
    per sample regardless of total parameter count.

    Args:
        n_samples: Number of random parameter initializations per data point.
        seed: Random seed for reproducibility.
    """

    def __init__(self, n_samples: int = 200, seed: int = 42):
        self.n_samples = n_samples
        self.seed = seed

    def gradient_variance_vs_width(
        self,
        ansatz_factory,              # fn(n_qubits, depth) -> BaseAnsatz
        encoding_factory,            # fn(n_qubits) -> BaseEncoding
        widths: list[int],
        depth: int = 2,
        observable: str = "global",  # "global" | "local"
        verbose: bool = True,
    ) -> dict[int, VarianceResult]:
        """Gradient variance as a function of circuit width (number of qubits).

        Args:
            ansatz_factory: Callable(n_qubits, depth) -> BaseAnsatz.
            encoding_factory: Callable(n_qubits) -> BaseEncoding.
            widths: List of n_qubits values to scan.
            depth: Fixed circuit depth.
            observable: "global" (PauliZ on qubit 0) or "local" (average PauliZ).
        """
        rng = np.random.default_rng(self.seed)
        results: dict[int, VarianceResult] = {}

        for n in widths:
            dev = make_device(backend="default.qubit", n_qubits=n, seed=self.seed)
            enc = encoding_factory(n)
            ans = ansatz_factory(n, depth)
            circuit = _make_circuit(enc, ans, n, dev, observable)
            param_idx = _robust_param_idx(ans.param_shape)

            result = _gradient_variance(
                circuit, ans.param_shape, n, self.n_samples, param_idx, rng
            )
            result.key = n
            results[n] = result

            if verbose:
                print(f"  n={n}: Var={result.variance:.3e} ± {result.std_err:.1e}")

        return results

    def gradient_variance_vs_depth(
        self,
        ansatz_factory,
        encoding_factory,
        depths: list[int],
        n_qubits: int = 4,
        observable: str = "global",
        verbose: bool = True,
    ) -> dict[int, VarianceResult]:
        """Gradient variance as a function of circuit depth.

        Args:
            depths: List of n_layers values to scan.
            n_qubits: Fixed number of qubits.
        """
        rng = np.random.default_rng(self.seed)
        results: dict[int, VarianceResult] = {}
        dev = make_device(backend="default.qubit", n_qubits=n_qubits, seed=self.seed)
        enc = encoding_factory(n_qubits)

        for d in depths:
            ans = ansatz_factory(n_qubits, d)
            circuit = _make_circuit(enc, ans, n_qubits, dev, observable)
            param_idx = _robust_param_idx(ans.param_shape)

            result = _gradient_variance(
                circuit, ans.param_shape, n_qubits, self.n_samples, param_idx, rng
            )
            result.key = d
            results[d] = result

            if verbose:
                print(f"  depth={d}: Var={result.variance:.3e} ± {result.std_err:.1e}")

        return results

    def compare_observables(
        self,
        ansatz_factory,
        encoding_factory,
        widths: list[int],
        depth: int = 2,
        verbose: bool = True,
    ) -> tuple[dict[int, VarianceResult], dict[int, VarianceResult]]:
        """Compares global vs local observable for all widths.

        Returns:
            (global_results, local_results) - both are dict[int, VarianceResult]
        """
        if verbose:
            print("Global observable (PauliZ on qubit 0):")
        global_res = self.gradient_variance_vs_width(
            ansatz_factory, encoding_factory, widths, depth, "global", verbose
        )
        if verbose:
            print("Local observable (average PauliZ):")
        local_res = self.gradient_variance_vs_width(
            ansatz_factory, encoding_factory, widths, depth, "local", verbose
        )
        return global_res, local_res
