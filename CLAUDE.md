# CLAUDE.md - AI Assistant Guide

This file captures the non-obvious constraints and design decisions in this repository. Read it before making changes.

---

## Environment

```bash
source .venv/bin/activate
pip install -e ".[dev]"
pytest --no-cov tests/unit/    # fast check; all 24 tests should pass
```

The virtual environment is at `.venv`. Python version: see `.python-version`. The package uses a `src` layout - all imports must be `from qml_research.*`, not relative imports from a working directory.

---

## Critical PennyLane API Constraints

**AngleEmbedding rotation strings:**
`qml.AngleEmbedding` requires `rotation="X"`, `"Y"`, or `"Z"`. Using `"RX"`, `"RY"`, `"RZ"` raises `ValueError` at runtime. This is enforced in `AngleEncoding` via `VALID_ROTATIONS = ("X", "Y", "Z")`.

**`qml.grad` keyword argument:**
PennyLane >= 0.40 uses `argnums=` (not `argnum=`). Example: `qml.grad(fn, argnums=1)`. Calling `qml.grad(cost_fn)(params)` with a single-argument function does not need `argnums`.

**`pennylane.numpy` for differentiable parameters:**
Parameters that will be differentiated with `qml.grad` must be `pennylane.numpy` arrays with `requires_grad=True`:
```python
import pennylane.numpy as pnp
params = pnp.array(initial_params, requires_grad=True)
```
Plain NumPy arrays passed to `qml.grad` silently produce zero gradients.

**`qml.Hamiltonian` coefficients:**
Coefficients must be a Python list of floats, not a NumPy array. Example for the local observable:
```python
coeffs = [1.0 / n_qubits] * n_qubits
obs_list = [qml.PauliZ(i) for i in range(n_qubits)]
H = qml.Hamiltonian(coeffs, obs_list)
```

---

## Gradient Computation Pitfalls

**Zero gradient from `phi` in StronglyEntanglingLayers:**
`StronglyEntanglingLayers` uses `Rot(phi, theta, omega)` per qubit. When starting from `|0>`, `Rz(phi)` adds only a global phase, so `d<O>/d(phi) = 0` identically. Always use `theta` (Euler index 1) or `omega` (Euler index 2) when measuring gradient variance.

This is encoded in `_robust_param_idx` in `src/qml_research/analysis/barren_plateau.py`:
```python
if len(param_shape) == 3 and param_shape[2] >= 3:
    return (0, 0, 1)   # first layer, first qubit, theta angle
```

**depth=1 zero gradient (physical, not a bug):**
With n=4 qubits and `StronglyEntanglingLayers` at depth=1, CNOT symmetry can cancel even the `theta` gradient. This is a genuine physical phenomenon. Barren plateau analyses should start from depth=2.

**Single-parameter shift vs full Jacobian:**
`BarrenPlateauAnalyzer` uses a manual single-parameter shift (2 circuit evaluations) instead of `qml.grad` over all parameters (2 × n_params evaluations). For n=8, depth=2 (48 params), this is a 24x speedup. Do not refactor to use `qml.grad` here.

---

## Encoding Signatures

Most encodings have the signature `circuit(self, x: np.ndarray)`. **`TrainableEncoding` is the exception:** it takes `circuit(self, x: np.ndarray, params: np.ndarray)` because data re-uploading requires trainable weights interleaved with the data. This difference propagates to `VQCClassifier._build_circuit()` - do not assume a uniform signature when composing encodings.

---

## Device Factory

`make_device()` in `src/qml_research/utils/device_config.py` tries `lightning.qubit` first and falls back to `default.qubit` if the C++ backend is not installed. This fallback is silent. Pass `backend="default.qubit"` explicitly in tests to ensure deterministic behavior.

Available presets: `"fast_sim"` (lightning.qubit), `"shot_sim"` (1024 shots), `"noisy_sim"` (default.mixed), `"default"`.

---

## Training Loop

`VQCTrainer` uses PennyLane's built-in optimizers (`qml.AdamOptimizer`, etc.), not PyTorch's. The training loop in `trainer.py` calls `opt.step_and_cost(cost_fn, params)` which updates `params` in-place and returns the loss.

Gradient norm is only computed when a `GradientVarianceLogger` callback is present (to avoid the extra circuit evaluations otherwise).

Available optimizers: `"adam"`, `"sgd"`, `"nesterov"`, `"adagrad"`, `"rotosolve"`. `rotosolve` ignores `learning_rate`.

---

## Kernel Efficiency

`ProjectedQuantumKernel.gram_matrix(X)` computes all feature vectors once via `feature_matrix(X)` (O(n) circuit calls), then uses NumPy broadcasting for squared distances (no additional circuit calls). This makes it ~20x faster than `FidelityKernel.gram_matrix()` for typical dataset sizes (n=90+).

Do not replace the broadcasting with a Python loop - the performance difference is significant for the ablation notebooks.

---

## Test Fixtures

Key fixtures in `tests/conftest.py`:

| Fixture | Description |
|---------|-------------|
| `small_device` | `default.qubit`, 4 qubits, session-scoped |
| `tiny_iris` | Binary Iris, 40 samples total |
| `angle_encoding_4q` | `AngleEncoding(4, rotation="Y")` - note `"Y"` not `"RY"` |
| `sea_ansatz_4q_2l` | `StronglyEntanglingAnsatz(4, 2)` |

---

## What Has Not Been Implemented Yet

The following are planned but not yet implemented:
- `tests/integration/` - end-to-end pipeline tests
- `experiments/configs/` - YAML experiment configurations
- `scripts/run_experiment.py`, `scripts/generate_report.py`
- Notebooks 00, 01, 02, 07, 08, 09 (notebooks 03, 04, 05, 06 are complete)
