# Contributing to QML Research | VQCForge

This document describes the development workflow, testing conventions, and patterns for extending the library. For contributions, please fork the repository.

---

## Development Setup

```bash
git clone https://github.com/salazarsebas/VQCForge.git
cd VQCForge

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate           # Windows

# Install in editable mode with development dependencies
pip install -e ".[dev]"

# Register the Jupyter kernel for notebooks
python -m ipykernel install --user --name qml-venv --display-name "QML Research"
```

Verify the installation:

```bash
python -c "import pennylane; print(pennylane.__version__)"
pytest --no-cov tests/unit/
```

---

## Running Tests

```bash
# Fast: unit tests only, no coverage instrumentation
pytest --no-cov tests/unit/

# Full suite with line-level coverage report
pytest tests/

# Target a specific module
pytest --no-cov tests/unit/test_encoding.py

# Exclude slow and hardware-dependent tests (default in CI)
pytest -m "not slow and not hardware" tests/
```

**Markers:**

| Marker | Meaning |
|--------|---------|
| `slow` | Test takes more than 10 seconds (e.g., full training loop or large barren plateau scan) |
| `hardware` | Test requires access to quantum hardware; skipped in simulated environments |

Mark slow tests with `@pytest.mark.slow` and hardware tests with `@pytest.mark.hardware`.

---

## Code Style

This project uses [ruff](https://docs.astral.sh/ruff/) for linting and formatting.

```bash
ruff check src/         # lint
ruff format src/        # format
```

Configuration is in `pyproject.toml` (`[tool.ruff]`). The line length limit is 100 characters.

**Comments:** Write comments only when the *why* is non-obvious - a hidden constraint, a subtle invariant, or a workaround for a specific bug. Do not describe what the code does; well-named identifiers do that already.

**Docstrings:** Public classes and functions should have a one-line docstring at minimum. Avoid multi-paragraph blocks. Reference the relevant paper (author, year) when a class implements a specific algorithm from the literature.

---

## Adding a New Encoding

1. Create `src/qml_research/encoding/your_encoding.py` and subclass `BaseEncoding`:

```python
from .base import BaseEncoding
import pennylane as qml
import numpy as np

class YourEncoding(BaseEncoding):
    """One-line description. Reference if applicable."""

    def __init__(self, n_qubits: int, your_param: int = 1):
        super().__init__(n_qubits)
        self.your_param = your_param

    def circuit(self, x: np.ndarray) -> None:
        # Apply PennyLane gates to encode x
        ...

    @property
    def n_input_features(self) -> int:
        # Return the number of features this encoding consumes
        return self.n_qubits
```

2. Export it in `src/qml_research/encoding/__init__.py`.

3. Add tests in `tests/unit/test_encoding.py` following the existing patterns. At minimum, verify that the circuit runs without error and that an invalid argument raises `ValueError`.

4. If the encoding has trainable parameters, set `has_trainable_params = True` (override the property from `BaseEncoding`) and implement a `param_shape` property. Update `VQCClassifier` if the `circuit(x, params)` two-argument signature is needed.

---

## Adding a New Ansatz

1. Create `src/qml_research/ansatz/your_ansatz.py` and subclass `BaseAnsatz`:

```python
from .base import BaseAnsatz
import pennylane as qml
import numpy as np

class YourAnsatz(BaseAnsatz):
    """One-line description."""

    def __init__(self, n_qubits: int, n_layers: int):
        super().__init__(n_qubits, n_layers)

    def circuit(self, params: np.ndarray) -> None:
        ...

    @property
    def param_shape(self) -> tuple[int, ...]:
        return (self.n_layers, self.n_qubits)
```

2. Export it in `src/qml_research/ansatz/__init__.py`.

3. Add unit tests verifying the `param_shape`, `n_params`, and that `circuit` applies gates to the correct wires.

---

## Pull Request Checklist

Before opening a pull request, verify the following:

- `pytest --no-cov tests/unit/` passes with no failures
- `ruff check src/` reports no issues
- New public classes and functions have at least a one-line docstring
- If a notebook is affected by the change, re-run all cells and clear output before committing
- No new `pennylane.numpy` vs `numpy` mismatches in code that feeds into `qml.grad`
- If a PennyLane API is used that has changed between minor versions, add a comment with the minimum version

---

## PennyLane API Notes

These constraints are easy to violate and have caused silent failures in this codebase:

- `qml.AngleEmbedding` accepts `rotation="X"`, `"Y"`, or `"Z"`. The strings `"RX"`, `"RY"`, `"RZ"` raise a `ValueError`.
- `qml.grad` uses `argnums=` (not `argnum=`) in PennyLane >= 0.40.
- Parameters passed to `qml.grad` must be `pennylane.numpy` arrays with `requires_grad=True`, not plain NumPy arrays.
- `qml.Hamiltonian(coeffs, obs_list)` requires `coeffs` to be a plain Python list of floats, not a NumPy array.
- For `StronglyEntanglingLayers` with shape `(L, n, 3)`, the first Euler angle (`phi`, index 2=0) applies `Rz` to `|0>` and contributes only a global phase - its gradient is identically zero. Use the `theta` angle (index 2=1) or `omega` (index 2=2) when measuring gradient variance.
