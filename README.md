# QML Research | VQCForge

**A research-grade benchmark library for quantum machine learning classification.**

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PennyLane](https://img.shields.io/badge/PennyLane-0.40%2B-blueviolet)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Overview

This library provides a systematic benchmark for comparing quantum and classical classification approaches on small-to-medium datasets. It implements three families of models - Variational Quantum Classifiers (VQC), Quantum Kernel methods, and classical baselines - with consistent interfaces that make controlled ablations straightforward.

The library goes beyond a typical tutorial by implementing research-grade components: the parameter-shift rule for exact gradient computation, kernel-target alignment (KTA) for kernel evaluation, and gradient variance analysis with bootstrap confidence intervals to characterize barren plateau phenomena. Every component is modular: encodings, ansatze, kernels, and analysis tools are interchangeable and independently testable.

The primary research questions driving this project are: (1) Under what conditions do quantum kernels outperform classical SVM kernels on structured datasets? (2) How does barren plateau severity scale with circuit width and depth, and does the choice of observable - global versus local - change the practical training regime? (3) Can VQC models trained with parameter-shift gradients compete with parameter-matched classical neural networks?

---

## Research Background

**Variational Quantum Classifiers** combine a data encoding circuit `U(x)` and a parameterized ansatz `V(theta)` into a single quantum circuit whose output is measured to produce class predictions. Training proceeds by optimizing `theta` via the parameter-shift rule, which yields exact analytic gradients using only 2 circuit evaluations per parameter.

**Quantum Kernel Methods** bypass variational training entirely. The fidelity kernel evaluates `k(x, x') = |<0|U(x)^† U(x')|0>|²` - the squared overlap between two encoded states - and passes the resulting kernel matrix to a classical SVM. The projected quantum kernel (Huang et al., 2021) instead maps each data point to a vector of local Pauli expectation values `f(x) = [<X_i>, <Y_i>, <Z_i>]` and applies an RBF kernel over these classical feature vectors, making it less susceptible to exponential concentration.

**Barren Plateaus** (McClean et al., 2018) are a fundamental trainability obstacle in quantum ML: for random circuits measured with a global observable, gradient variance decays exponentially in the number of qubits (`Var ~ 2^{-n}`). Local observables exhibit only polynomial decay, which motivates the observable comparison experiments in this library.

---

## Installation

**Requirements:** Python 3.11+, PennyLane 0.40+, PyTorch 2.3+

```bash
# Clone the repository
git clone https://github.com/salazarsebas/VQCForge.git
cd VQCForge

# Install in editable mode with development dependencies
pip install -e ".[dev]"
```

Register the Jupyter kernel to use the notebooks:

```bash
python -m ipykernel install --user --name qml-venv --display-name "QML Research"
```

The device factory automatically uses `lightning.qubit` (C++ accelerated simulator) when available and falls back to `default.qubit` otherwise. No additional configuration is required.

---

## Quick Start

```python
import numpy as np
from qml_research.data import DatasetLoader
from qml_research.encoding import AngleEncoding
from qml_research.ansatz import StronglyEntanglingAnsatz
from qml_research.circuits import VQCClassifier
from qml_research.training import VQCTrainer, TrainingHistory
from qml_research.utils.device_config import make_device

# Load binary Iris dataset, reduce to 4 features, normalize to [-pi, pi]
loader = DatasetLoader(random_state=42)
data = loader.load("iris", n_features=4, binary=True)

# Build components
n_qubits = 4
device = make_device(backend="default.qubit", n_qubits=n_qubits)
encoding = AngleEncoding(n_qubits=n_qubits, rotation="Y")
ansatz = StronglyEntanglingAnsatz(n_qubits=n_qubits, n_layers=2)
model = VQCClassifier(encoding, ansatz, n_qubits=n_qubits, n_classes=2, device=device)

# Train
trainer = VQCTrainer(model, optimizer="adam", learning_rate=0.01, loss_fn="cross_entropy")
history = trainer.fit(data.X_train, data.y_train, data.X_val, data.y_val, n_epochs=50)

# Evaluate
from sklearn.metrics import accuracy_score
params = trainer.final_params
y_pred = model.predict(data.X_test, params)
print(f"Test accuracy: {accuracy_score(data.y_test, y_pred):.3f}")
print(f"Best val accuracy: {history.best_val_acc():.3f}")
```

**Quantum kernel example:**

```python
from qml_research.kernels import FidelityKernel

kernel = FidelityKernel(encoding=encoding, n_qubits=n_qubits)
svm, K_train = kernel.fit_svm(data.X_train, data.y_train, C=1.0)
y_pred, y_proba = kernel.predict_svm(svm, data.X_test, data.X_train)
print(f"Kernel-target alignment: {kernel.target_alignment(data.X_train, data.y_train):.4f}")
```

---

## Project Structure

```
VQCForge/
├── pyproject.toml                    # Package metadata and dependencies
├── README.md
├── CONTRIBUTING.md
├── CLAUDE.md                         # AI assistant guide
│
├── src/qml_research/
│   ├── data/
│   │   └── datasets.py               # DatasetLoader, DatasetSplit
│   ├── encoding/
│   │   ├── base.py                   # BaseEncoding abstract class
│   │   ├── angle.py                  # AngleEncoding (qml.AngleEmbedding)
│   │   ├── amplitude.py              # AmplitudeEncoding (qml.AmplitudeEmbedding)
│   │   ├── iqp.py                    # IQPEncoding (qml.IQPEmbedding)
│   │   └── trainable.py              # TrainableEncoding (data re-uploading)
│   ├── ansatz/
│   │   ├── base.py                   # BaseAnsatz abstract class
│   │   ├── strongly_entangling.py    # StronglyEntanglingAnsatz
│   │   ├── hardware_efficient.py     # HardwareEfficientAnsatz
│   │   └── qaoa_inspired.py          # QAOAInspiredAnsatz
│   ├── circuits/
│   │   ├── vqc.py                    # VQCClassifier
│   │   └── kernel.py                 # QuantumKernelCircuit
│   ├── training/
│   │   ├── trainer.py                # VQCTrainer, TrainingHistory
│   │   └── callbacks.py              # EarlyStopping, GradientVarianceLogger, ModelCheckpoint
│   ├── kernels/
│   │   ├── fidelity_kernel.py        # FidelityKernel
│   │   └── projected_kernel.py       # ProjectedQuantumKernel
│   ├── analysis/
│   │   └── barren_plateau.py         # BarrenPlateauAnalyzer, VarianceResult
│   ├── baselines/
│   │   └── classical_models.py       # ClassicalBaselines
│   └── utils/
│       ├── device_config.py          # make_device, make_device_from_preset
│       ├── metrics.py                # classification_report_quantum, kernel_target_alignment
│       └── visualization.py          # plotting utilities
│
├── notebooks/
│   └── (see Notebook Guide below)
│
├── experiments/
│   ├── configs/                      # YAML experiment configurations
│   └── results/                      # Auto-generated (gitignored except summaries)
│
└── tests/
    ├── conftest.py                   # Shared fixtures
    ├── unit/                         # Unit tests for each module
    └── integration/                  # End-to-end pipeline tests
```

---

## Notebook Guide

The notebooks form a progressive research narrative, each building on prior results.

| # | Notebook | Description |
|---|----------|-------------|
| 00 | `00_setup_and_sanity.ipynb` | Environment validation, device benchmarks, circuit drawing |
| 01 | `01_data_encoding.ipynb` | Compare all four encoding strategies; visualize induced kernel matrices |
| 02 | `02_ansatz_design.ipynb` | Circuit diagrams, gate counts via `qml.specs`, expressibility preview |
| 03 | `03_vqc_training.ipynb` | Training deep dive: optimizer comparison, loss landscape, decision boundary |
| 04 | `04_quantum_kernels.ipynb` | Fidelity vs projected kernel, KTA, SVC with precomputed kernel |
| 05 | `05_barren_plateau_analysis.ipynb` | Gradient variance vs width and depth; global vs local observable comparison |
| 06 | `06_expressibility_metrics.ipynb` | KL divergence to Haar measure; Meyer-Wallach entanglement capacity |
| 07 | `07_classical_baselines.ipynb` | Benchmark: VQC and kernels against parameter-matched classical models |
| 08 | `08_ablation_studies.ipynb` | Systematic ablations: encoding x ansatz x depth x dataset |
| 09 | `09_full_benchmark.ipynb` | Aggregated results, Wilcoxon significance tests, publication-quality figures |

---

## API Overview

| Module | Key Classes |
|--------|-------------|
| `qml_research.data` | `DatasetLoader` - load, preprocess, and split datasets; `DatasetSplit` - typed data container |
| `qml_research.encoding` | `AngleEncoding`, `AmplitudeEncoding`, `IQPEncoding`, `TrainableEncoding` |
| `qml_research.ansatz` | `StronglyEntanglingAnsatz`, `HardwareEfficientAnsatz`, `QAOAInspiredAnsatz` |
| `qml_research.circuits` | `VQCClassifier` - full classification circuit; `QuantumKernelCircuit` - kernel overlap circuit |
| `qml_research.training` | `VQCTrainer` - training loop with PennyLane optimizers; `TrainingHistory` - metrics container |
| `qml_research.kernels` | `FidelityKernel` - state fidelity kernel; `ProjectedQuantumKernel` - RBF over Pauli features |
| `qml_research.analysis` | `BarrenPlateauAnalyzer` - gradient variance scaling experiments |
| `qml_research.baselines` | `ClassicalBaselines` - SVM, MLP, Random Forest, Logistic Regression |
| `qml_research.utils` | `make_device` - device factory; plotting and metrics utilities |

---

## Testing

```bash
# Fast: unit tests only, no coverage overhead
pytest --no-cov tests/unit/

# Full suite with coverage report
pytest tests/

# Skip slow and hardware-dependent tests
pytest -m "not slow and not hardware" tests/
```

The test suite has 24 unit tests covering encodings, ansatze, circuits, and kernels.

---

## References

- McClean, J. R., Boixo, S., Smelyanskiy, V. N., Babbush, R., & Neven, H. (2018). Barren plateaus in quantum neural network training landscapes. *Nature Communications*, 9(1), 4812.
- Huang, H. Y., Broughton, M., Mohseni, M., Babbush, R., Boixo, S., Neven, H., & McClean, J. R. (2021). Power of data in quantum machine learning. *Nature Communications*, 12(1), 2631.
- Sim, S., Johnson, P. D., & Aspuru-Guzik, A. (2019). Expressibility and entangling capability of parameterized quantum circuits for hybrid quantum-classical algorithms. *Advanced Quantum Technologies*, 2(12), 1900070.
- Perez-Salinas, A., Cervera-Lierta, A., Gil-Fuster, E., & Latorre, J. I. (2020). Data re-uploading for a universal quantum classifier. *Quantum*, 4, 226.
- Schuld, M., Bocharov, A., Svore, K. M., & Wiebe, N. (2020). Circuit-centric quantum classifiers. *Physical Review A*, 101(3), 032308.
