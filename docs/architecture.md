# Architecture

This document describes how the modules fit together, the design decisions behind the key abstractions, and the performance-sensitive implementation choices.

---

## Module Dependency Graph

```
data/datasets.py
       |
       v
encoding/          ansatz/
(BaseEncoding)     (BaseAnsatz)
       \               /
        \             /
         v           v
       circuits/vqc.py          circuits/kernel.py
       (VQCClassifier)          (QuantumKernelCircuit)
              |                         |
              v                         v
       training/trainer.py      kernels/fidelity_kernel.py
       (VQCTrainer)             kernels/projected_kernel.py
              |
              v
       analysis/barren_plateau.py
       (BarrenPlateauAnalyzer)

utils/device_config.py  <-- used by all circuit-level modules
utils/metrics.py        <-- used by training and evaluation
utils/visualization.py  <-- used by notebooks
baselines/              <-- independent; used in comparison notebooks
```

The `data` module has no dependencies on other `qml_research` subpackages. `encoding` and `ansatz` depend only on PennyLane. Everything else composes these primitives.

---

## Circuit Construction Pattern

`VQCClassifier` is the central assembly point. Its `_build_circuit()` method closes over the encoding and ansatz instances and returns a single `@qml.qnode`:

```python
@qml.qnode(device, diff_method="parameter-shift")
def circuit(x, params):
    encoding.circuit(x)      # data encoding layer
    ansatz.circuit(params)   # trainable variational layer
    return [qml.expval(PauliZ(w)) for w in measurement_wires]
```

The circuit is built once at construction time and reused for every forward pass, prediction, and gradient computation. This avoids the overhead of re-tracing the circuit.

**Why `diff_method="parameter-shift"` and not `"backprop"`?**

Backpropagation through a quantum circuit requires storing the full statevector at each gate, which uses O(2^n) memory per parameter. Parameter-shift uses only 2 circuit evaluations per parameter and is exact (not an approximation) for the rotation gates used here. For n=8 qubits and a depth-2 StronglyEntangling ansatz (48 parameters), parameter-shift requires 96 forward passes to compute the full gradient; backprop would require O(2^8 × 48) memory per batch element. For the batch sizes used in this research (10–50 samples), parameter-shift is both practical and correct.

---

## Parameter-Shift Rule

For any expectation value of the form `<H>(theta)` where the parameter appears in a gate `exp(-i theta P / 2)` (P a Pauli), the exact gradient is:

```
d<H>/d(theta) = [<H>(theta + pi/2) - <H>(theta - pi/2)] / 2
```

This requires exactly 2 forward evaluations per parameter regardless of circuit depth or qubit count. `VQCTrainer` calls `opt.step_and_cost(cost_fn, params)` which internally applies parameter-shift via `qml.grad`.

`BarrenPlateauAnalyzer` uses an explicit manual implementation (`_single_param_gradient` in `analysis/barren_plateau.py`) over a single selected parameter rather than the full Jacobian. For n=8, depth=2 (48 params), this reduces circuit evaluations from 2×48=96 to 2 per sample - a 48x speedup with no loss of information for the variance measurement, since variance is measured over the marginal distribution of a single parameter.

---

## The `_robust_param_idx` Design Decision

`StronglyEntanglingLayers` uses `Rot(phi, theta, omega)` per qubit. This decomposes as `Rz(omega) Ry(theta) Rz(phi)`. Applied to the initial state `|0>`:

- `Rz(phi)|0> = e^{-i phi/2}|0>`: only a global phase, which cancels in any expectation value.
- `d<O>/d(phi) = 0` identically for any observable O, from any initial state `|0>`.

Using `param_idx=(0,0,0)` (the `phi` angle) would always produce zero variance, making the barren plateau analysis uninformative. `_robust_param_idx` returns `(0,0,1)` to select `theta` (the `Ry` component), which generates genuine superposition from `|0>` and has non-zero gradient.

---

## Observable Choice and Barren Plateaus

The `BarrenPlateauAnalyzer` supports two observables:

**Global observable** (`"global"`): `PauliZ` on qubit 0.

For a random unitary `U(theta)` in the 2-design limit, the gradient variance scales as:

```
Var[d<Z_0>/d(theta_k)] ~ Tr[Z_0^2] / (2^{2n} - 1) ~ 2^{-2n}
```

This exponential suppression in `n` is the barren plateau effect (McClean et al., 2018). The measurement basis `Z_0` is a global operator from the perspective of the Hilbert space dimension.

**Local observable** (`"local"`): average of `PauliZ` over all qubits, implemented as `qml.Hamiltonian([1/n]*n, [PauliZ(i) for i in range(n)])`.

For local observables, the variance decay is polynomial rather than exponential:

```
Var[d<H_local>/d(theta_k)] ~ poly(1/n)
```

This is the basis for the common recommendation to use local cost functions in variational algorithms (Cerezo et al., 2021). The comparison experiment in notebook 05 reproduces this qualitative difference.

---

## Kernel Efficiency

**FidelityKernel**: evaluates `k(x_i, x_j) = |<0|U(x_i)^† U(x_j)|0>|²` via `qml.kernels.square_kernel_matrix`. This requires O(n²) circuit evaluations to fill an n×n Gram matrix.

**ProjectedQuantumKernel**: the Gram matrix computation proceeds in two stages:

1. `feature_matrix(X)`: run the encoding circuit once per sample to produce `F[i] = [<X_j>, <Y_j>, <Z_j>] for j in range(n_qubits)`. This is O(n) circuit calls.

2. `gram_matrix`: compute `||F[i] - F[j]||²` for all pairs using NumPy broadcasting (no circuit calls):
   ```python
   sq_dists = np.sum((F[:, None, :] - F[None, :, :]) ** 2, axis=-1)
   K = np.exp(-gamma * sq_dists)
   ```

For n=90 training samples, FidelityKernel needs 90×91/2=4095 circuit evaluations; ProjectedQuantumKernel needs 90. This difference (~20–50x) is significant in practice: see the timing comparison in notebook 04.

---

## Training Loop Design

`VQCTrainer` uses PennyLane's autograd system (`pennylane.numpy`) rather than the PyTorch interface. The reasons:

1. **No interface conversion overhead.** Using the PyTorch interface would require `qml.device(..., interface="torch")` and converting NumPy arrays to tensors at every step.
2. **Native optimizer support.** `qml.AdamOptimizer`, `qml.RotosolveOptimizer`, and other PennyLane optimizers work directly with `pennylane.numpy` arrays and are designed around the parameter-shift workflow.
3. **Clearer gradient flow.** `pnp.array(params, requires_grad=True)` makes the differentiation target explicit; there is no ambiguity about which tensors are tracked.

The cost function is a closure built fresh each epoch (or each batch) over `X_batch, y_batch`. PennyLane's `opt.step_and_cost(cost_fn, params)` returns both the updated parameters and the loss value, saving one forward pass compared to separate `step` and `cost` calls.

---

## Encoding and Ansatz Abstract Interfaces

Both `BaseEncoding` and `BaseAnsatz` are minimal abstract classes designed for in-circuit composition:

```python
class BaseEncoding(ABC):
    def circuit(self, x: np.ndarray) -> None: ...    # applies gates, returns nothing
    def n_input_features(self) -> int: ...
    def has_trainable_params(self) -> bool: ...       # False for most encodings

class BaseAnsatz(ABC):
    def circuit(self, params: np.ndarray) -> None: ... # applies gates, returns nothing
    def param_shape(self) -> tuple[int, ...]: ...
    def init_params(self, seed: int) -> np.ndarray: ...
```

Both `circuit` methods are PennyLane-style: they apply gates to the currently active device context and return `None`. They are designed to be called inside a `@qml.qnode` context, not as standalone functions.

The only exception is `TrainableEncoding`, which takes `circuit(x, params)` because data re-uploading (Perez-Salinas et al., 2020) interleaves parameterized gates with the encoding. This means `VQCClassifier._build_circuit()` must handle this case separately if `encoding.has_trainable_params` is `True`.
