# API Reference

Complete reference for all public classes and functions in `qml_research`.

---

## `qml_research.data`

### `DatasetSplit`

A typed container for a split dataset. All arrays are `float64` (features) or `int` (labels).

```python
@dataclass
class DatasetSplit:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    n_features: int
    n_classes: int
    name: str
    preprocessing_info: dict          # PCA explained variance, normalization range, etc.

    # Computed properties
    n_train: int                      # len(X_train)
    n_val: int                        # len(X_val)
    n_test: int                       # len(X_test)
```

### `DatasetLoader`

```python
class DatasetLoader:
    SUPPORTED = ["iris", "wine", "breast_cancer", "mnist_2class", "moons", "circles"]

    def __init__(self, random_state: int = 42)

    def load(
        self,
        name: str,
        n_features: int | None = None,
        n_samples: int | None = None,
        binary: bool = True,
        test_size: float = 0.2,
        val_size: float = 0.1,
        normalize: bool = True,
        feature_range: tuple[float, float] = (-np.pi, np.pi),
    ) -> DatasetSplit
```

**Parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `name` | required | Dataset name from `SUPPORTED` |
| `n_features` | `None` | If set, applies PCA to reduce to this many features |
| `n_samples` | `None` | If set, randomly subsamples to this many examples |
| `binary` | `True` | Keeps only the first two classes (labels 0 and 1) |
| `test_size` | `0.2` | Fraction of total data reserved for test |
| `val_size` | `0.1` | Fraction of total data reserved for validation |
| `normalize` | `True` | Applies StandardScaler then MinMaxScaler to `feature_range` |
| `feature_range` | `(-pi, pi)` | Target range after normalization |

**Dataset details:**

| Dataset | Raw features | Raw samples | Notes |
|---------|-------------|-------------|-------|
| `iris` | 4 | 150 | 3 classes; `binary=True` keeps classes 0 and 1 |
| `wine` | 13 | 178 | 3 classes; `binary=True` keeps classes 0 and 1 |
| `breast_cancer` | 30 | 569 | Binary by default |
| `mnist_2class` | 784 | ~12,000 | Digits 3 vs 6; fetched from OpenML |
| `moons` | 2 | 300 | Synthetic two-moon distribution |
| `circles` | 2 | 300 | Synthetic concentric circles |

---

## `qml_research.encoding`

All encodings subclass `BaseEncoding` and implement `circuit(x)`. The `circuit` method applies PennyLane gates to the active device context and returns `None`.

### `BaseEncoding`

```python
class BaseEncoding(ABC):
    def __init__(self, n_qubits: int)

    @abstractmethod
    def circuit(self, x: np.ndarray) -> None
        # Applies encoding gates; called inside @qml.qnode

    @property
    def n_input_features(self) -> int
        # Number of features consumed by this encoding (default: n_qubits)

    @property
    def has_trainable_params(self) -> bool
        # True only for TrainableEncoding
```

### `AngleEncoding`

Encodes each feature `x[i]` as a single-qubit rotation `R(x[i])` on qubit `i`. Requires exactly `n_qubits` features.

```python
class AngleEncoding(BaseEncoding):
    VALID_ROTATIONS = ("X", "Y", "Z")

    def __init__(self, n_qubits: int, rotation: str = "Y")
        # rotation: "X", "Y", or "Z" - NOT "RX", "RY", "RZ"

    def circuit(self, x: np.ndarray) -> None
```

### `AmplitudeEncoding`

Encodes `2^n` features into the amplitude vector of an `n`-qubit state. Uses `qml.AmplitudeEmbedding` with automatic normalization.

```python
class AmplitudeEncoding(BaseEncoding):
    def __init__(self, n_qubits: int, normalize: bool = True)

    def circuit(self, x: np.ndarray) -> None

    @property
    def n_input_features(self) -> int
        # Returns 2 ** n_qubits
```

### `IQPEncoding`

Instantaneous Quantum Polynomial (IQP) encoding. Applies diagonal feature maps suitable for kernel estimation.

```python
class IQPEncoding(BaseEncoding):
    def __init__(self, n_qubits: int, n_layers: int = 2, include_cross_terms: bool = True)

    def circuit(self, x: np.ndarray) -> None
```

### `TrainableEncoding`

Data re-uploading encoding (Perez-Salinas et al., 2020). Interleaves parameterized rotations with the data encoding, allowing the circuit to learn a feature map rather than using a fixed one.

**Note:** `circuit` takes two arguments - `(x, params)` - unlike all other encodings.

```python
class TrainableEncoding(BaseEncoding):
    def __init__(self, n_qubits: int, n_layers: int = 1)

    def circuit(self, x: np.ndarray, params: np.ndarray) -> None
        # params shape: (n_layers, n_qubits)

    @property
    def param_shape(self) -> tuple[int, int]
        # (n_layers, n_qubits)

    @property
    def has_trainable_params(self) -> bool
        # True
```

---

## `qml_research.ansatz`

All ansatze subclass `BaseAnsatz` and implement `circuit(params)` and `param_shape`.

### `BaseAnsatz`

```python
class BaseAnsatz(ABC):
    def __init__(self, n_qubits: int, n_layers: int)

    @abstractmethod
    def circuit(self, params: np.ndarray) -> None

    @property
    @abstractmethod
    def param_shape(self) -> tuple[int, ...]

    @property
    def n_params(self) -> int
        # Product of all param_shape dimensions

    def init_params(self, seed: int = 42) -> np.ndarray
        # Random initialization in [0, 2*pi)
```

### `StronglyEntanglingAnsatz`

Applies `qml.StronglyEntanglingLayers`: alternating layers of arbitrary `Rot(phi, theta, omega)` rotations and CNOTs with increasing ranges. High expressibility. Reference: Schuld et al., PRA 2020.

```python
class StronglyEntanglingAnsatz(BaseAnsatz):
    def __init__(self, n_qubits: int, n_layers: int, ranges: list[int] | None = None)
        # ranges: CNOT range per layer; None uses PennyLane defaults

    def circuit(self, params: np.ndarray) -> None

    @property
    def param_shape(self) -> tuple[int, int, int]
        # (n_layers, n_qubits, 3)
```

**Gradient note:** Index `(l, q, 0)` is the `phi` Euler angle, which applies `Rz` to `|0>` - global phase only, zero gradient. Use index `(l, q, 1)` (theta) or `(l, q, 2)` (omega) for gradient measurements.

### `HardwareEfficientAnsatz`

Alternating layers of RY/RZ rotations with linear CNOT entanglement. Designed to minimize two-qubit gate count for near-term hardware.

```python
class HardwareEfficientAnsatz(BaseAnsatz):
    def __init__(
        self,
        n_qubits: int,
        n_layers: int,
        rotation_gates: list[str] | None = None,  # default: ["RY", "RZ"]
        entanglement: str = "linear",              # "linear" | "circular" | "all"
    )

    def circuit(self, params: np.ndarray) -> None

    @property
    def param_shape(self) -> tuple[int, int, int]
        # (n_layers, n_qubits, len(rotation_gates))
```

### `QAOAInspiredAnsatz`

Alternating cost (ZZ Ising interaction) and mixer (RX) layers inspired by the Quantum Approximate Optimization Algorithm. Starts from the uniform superposition state.

```python
class QAOAInspiredAnsatz(BaseAnsatz):
    def __init__(
        self,
        n_qubits: int,
        n_layers: int,
        edges: list[tuple[int, int]] | None = None,  # default: linear chain
    )

    def circuit(self, params: np.ndarray) -> None
        # params[:, 0] = gamma (cost angles); params[:, 1] = beta (mixer angles)

    @property
    def param_shape(self) -> tuple[int, int]
        # (n_layers, 2)  - one (gamma, beta) pair per layer
```

---

## `qml_research.circuits`

### `VQCClassifier`

Assembles an encoding and an ansatz into a single differentiable QNode for classification.

```python
class VQCClassifier:
    def __init__(
        self,
        encoding: BaseEncoding,
        ansatz: BaseAnsatz,
        n_qubits: int,
        n_classes: int,
        device: qml.Device,
        measurement: str = "expval",           # "expval" | "probs"
        observable: str = "PauliZ",            # "PauliZ" | "PauliX" | "PauliY"
        measurement_wires: list[int] | None = None,
        # default: [0] for binary; [0, ..., ceil(log2(n_classes))-1] otherwise
    )

    def forward(self, x: np.ndarray, params: np.ndarray) -> np.ndarray
        # Raw circuit output for a single sample

    def predict_proba(self, X: np.ndarray, params: np.ndarray) -> np.ndarray
        # Shape (n_samples, n_classes); converts expval in [-1,1] to probability in [0,1]

    def predict(self, X: np.ndarray, params: np.ndarray) -> np.ndarray
        # Shape (n_samples,); argmax of predict_proba

    @property
    def param_shape(self) -> tuple[int, ...]
        # Delegates to ansatz.param_shape

    def init_params(self, seed: int = 42) -> np.ndarray
        # Random initial parameters from ansatz.init_params

    def draw(self, x_sample: np.ndarray | None = None) -> str
        # ASCII circuit diagram via qml.draw
```

**Expval to probability conversion:** For `measurement="expval"`, the raw output `r ∈ [-1, 1]` is converted to `prob(class=1) = (1 - r) / 2`. This maps `r=-1` (state |0>) to `prob=1.0` and `r=+1` (state |1>) to `prob=0.0`.

### `QuantumKernelCircuit`

Low-level circuit builder for the fidelity kernel `k(x, x') = |<0|U(x)^† U(x')|0>|²`.

```python
class QuantumKernelCircuit:
    def __init__(self, encoding: BaseEncoding, n_qubits: int, device: qml.Device)

    def kernel_fn(self, x1: np.ndarray, x2: np.ndarray) -> float
        # Returns |<0|U(x1)^† U(x2)|0>|^2

    def kernel_matrix(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray
        # K[i,j] = kernel_fn(X1[i], X2[j])

    def gram_matrix(self, X: np.ndarray) -> np.ndarray
        # Symmetric Gram matrix K[i,j] = kernel_fn(X[i], X[j])
```

Note: `FidelityKernel` in `qml_research.kernels` wraps this circuit with additional SVM utilities and is the preferred interface for kernel experiments.

---

## `qml_research.training`

### `TrainingHistory`

```python
@dataclass
class TrainingHistory:
    train_loss: list[float]
    val_loss: list[float]
    train_acc: list[float]
    val_acc: list[float]
    grad_norms: list[float]    # nan unless GradientVarianceLogger is used
    n_epochs_run: int

    def best_val_acc(self) -> float
    def best_val_loss(self) -> float
```

### `VQCTrainer`

```python
class VQCTrainer:
    def __init__(
        self,
        model: VQCClassifier,
        optimizer: str = "adam",         # "adam" | "sgd" | "nesterov" | "adagrad" | "rotosolve"
        learning_rate: float = 0.01,     # ignored for "rotosolve"
        loss_fn: str = "cross_entropy",  # "cross_entropy" | "mse"
        callbacks: list[BaseCallback] | None = None,
        verbose: bool = True,
    )

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        n_epochs: int = 50,
        batch_size: int | None = None,   # None uses the full training set
    ) -> TrainingHistory

    @property
    def final_params(self) -> np.ndarray | None
        # Parameters after the last completed epoch; None before fit() is called
```

### Callbacks

All callbacks subclass `BaseCallback` and implement `on_epoch_end(epoch, logs)`.

The `logs` dict available in `on_epoch_end` contains:
`train_loss`, `val_loss`, `train_acc`, `val_acc`, `grad_norm`, `params`.

#### `EarlyStopping`

```python
class EarlyStopping(BaseCallback):
    def __init__(
        self,
        patience: int = 10,
        monitor: str = "val_loss",
        min_delta: float = 1e-4,
        mode: str = "min",           # "min" for loss, "max" for accuracy
    )

    stop_training: bool              # True after patience is exceeded
```

#### `GradientVarianceLogger`

Enables gradient norm computation in the training loop (adds 1 `qml.grad` call per epoch).

```python
class GradientVarianceLogger(BaseCallback):
    grad_norms: list[float]          # populated during training
```

#### `ModelCheckpoint`

Saves the best parameters seen during training according to a monitored metric.

```python
class ModelCheckpoint(BaseCallback):
    def __init__(self, monitor: str = "val_acc", mode: str = "max")

    best: float | None               # best metric value seen
    best_params: np.ndarray | None   # parameters at the best epoch
```

---

## `qml_research.kernels`

### `FidelityKernel`

Quantum kernel based on state fidelity: `k(x, x') = |<0|U(x)^† U(x')|0>|²`. Positive semi-definite by construction under noiseless simulation.

```python
class FidelityKernel:
    def __init__(
        self,
        encoding: BaseEncoding,
        n_qubits: int,
        device: qml.Device | None = None,  # default: default.qubit
    )

    def __call__(self, x1: np.ndarray, x2: np.ndarray) -> float
        # Evaluates k(x1, x2)

    def matrix(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray
        # K[i,j] = k(X1[i], X2[j]) - rectangular matrix

    def gram_matrix(self, X: np.ndarray) -> np.ndarray
        # Symmetric Gram matrix; uses qml.kernels.square_kernel_matrix

    def target_alignment(self, X: np.ndarray, y: np.ndarray) -> float
        # Kernel-target alignment in [-1, 1]

    def polarity(self, X: np.ndarray, y: np.ndarray) -> float
        # Unnormalized version of KTA

    def build_svm(self, C: float = 1.0) -> SVC
        # Returns SVC(kernel="precomputed") for use with gram_matrix

    def fit_svm(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        C: float = 1.0,
    ) -> tuple[SVC, np.ndarray]
        # Returns (fitted_svm, K_train)

    def predict_svm(
        self,
        svm: SVC,
        X_test: np.ndarray,
        X_train: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]
        # Returns (class_predictions, class_probabilities)
```

### `ProjectedQuantumKernel`

RBF kernel over local Pauli expectation values: `k(x, x') = exp(-gamma * ||f(x) - f(x')||²)` where `f(x) = [<X_i>, <Y_i>, <Z_i>]` per qubit. Reference: Huang et al., Nature Communications 2021.

```python
class ProjectedQuantumKernel:
    def __init__(
        self,
        encoding: BaseEncoding,
        n_qubits: int,
        device: qml.Device | None = None,
        gamma: float | None = None,          # default: 1 / feature_dim
        observables: list[str] | None = None, # default: ["X", "Y", "Z"]
    )

    @property
    def feature_dim(self) -> int
        # n_qubits * len(observables)

    def feature_vector(self, x: np.ndarray) -> np.ndarray
        # Shape (feature_dim,) - requires 1 circuit evaluation

    def feature_matrix(self, X: np.ndarray) -> np.ndarray
        # Shape (n_samples, feature_dim) - requires n circuit evaluations

    def __call__(self, x1: np.ndarray, x2: np.ndarray) -> float
        # k(x1, x2) = exp(-gamma * ||f(x1) - f(x2)||^2)

    def gram_matrix(self, X: np.ndarray) -> np.ndarray
        # Efficient: computes feature_matrix once, then uses NumPy broadcasting

    def matrix(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray
        # Rectangular K[i,j] = k(X1[i], X2[j])

    def target_alignment(self, X: np.ndarray, y: np.ndarray) -> float
        # KTA computed from precomputed Gram matrix

    def fit_svm(self, X_train, y_train, C=1.0) -> tuple[SVC, np.ndarray]
    def predict_svm(self, svm, X_test, X_train) -> tuple[np.ndarray, np.ndarray]
```

---

## `qml_research.analysis`

### `VarianceResult`

```python
@dataclass
class VarianceResult:
    key: int | float        # n_qubits or depth value for this measurement
    variance: float         # Var_{theta,x}[d<O>/d(theta_k)]
    std_err: float          # Bootstrap standard error of the variance estimate
    samples: np.ndarray     # Individual gradient values (shape: (n_samples,))
```

### `BarrenPlateauAnalyzer`

Measures gradient variance as a function of circuit width (n_qubits) and depth (n_layers) using the parameter-shift rule over random parameter initializations.

Uses single-parameter shift (2 circuit evaluations per sample) rather than the full Jacobian for efficiency.

```python
class BarrenPlateauAnalyzer:
    def __init__(self, n_samples: int = 200, seed: int = 42)

    def gradient_variance_vs_width(
        self,
        ansatz_factory,               # Callable: (n_qubits, depth) -> BaseAnsatz
        encoding_factory,             # Callable: (n_qubits) -> BaseEncoding
        widths: list[int],            # n_qubits values to scan
        depth: int = 2,
        observable: str = "global",   # "global" | "local"
        verbose: bool = True,
    ) -> dict[int, VarianceResult]
        # Keys are n_qubits values

    def gradient_variance_vs_depth(
        self,
        ansatz_factory,
        encoding_factory,
        depths: list[int],            # n_layers values to scan
        n_qubits: int = 4,
        observable: str = "global",
        verbose: bool = True,
    ) -> dict[int, VarianceResult]
        # Keys are depth values

    def compare_observables(
        self,
        ansatz_factory,
        encoding_factory,
        widths: list[int],
        depth: int = 2,
        verbose: bool = True,
    ) -> tuple[dict[int, VarianceResult], dict[int, VarianceResult]]
        # Returns (global_results, local_results)
```

---

## `qml_research.baselines`

### `ClassicalBaselines`

Trains and evaluates a standard set of scikit-learn classifiers for comparison with quantum models.

```python
class ClassicalBaselines:
    def __init__(self, random_state: int = 42, n_quantum_params: int | None = None)
        # n_quantum_params: if set, adds an "MLP-Matched" model with comparable parameter count

    def get_models(self) -> dict[str, BaseEstimator]
        # Returns: SVM-RBF, SVM-Linear, LogReg, RF, MLP-Small, (MLP-Matched if n_quantum_params set)

    def fit_all(self, X_train, y_train) -> dict[str, BaseEstimator]
        # Trains all models; returns {name: fitted_model}

    def evaluate_all(
        self,
        fitted_models: dict[str, BaseEstimator],
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> pd.DataFrame
        # Returns DataFrame with columns: accuracy, f1, auc_roc (when applicable)

    def parameter_count(self, model: BaseEstimator) -> int
        # Counts trainable parameters in a fitted scikit-learn model
```

---

## `qml_research.utils`

### `device_config`

```python
DEVICE_PRESETS = {
    "fast_sim": {"backend": "lightning.qubit", "shots": None},
    "shot_sim": {"backend": "default.qubit", "shots": 1024},
    "noisy_sim": {"backend": "default.mixed", "shots": None},
    "default": {"backend": "default.qubit", "shots": None},
}

def make_device(
    backend: str = "lightning.qubit",
    n_qubits: int = 4,
    shots: int | None = None,
    seed: int = 42,
) -> qml.Device
    # Falls back to default.qubit if lightning.qubit is unavailable

def make_device_from_preset(
    preset: str = "fast_sim",
    n_qubits: int = 4,
    seed: int = 42,
) -> qml.Device
```

### `metrics`

```python
def classification_report_quantum(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict
    # Returns: {"accuracy": float, "f1": float, "auc_roc": float (if binary and y_proba given)}

def kernel_target_alignment(K: np.ndarray, y: np.ndarray) -> float
    # Normalized alignment between kernel matrix K and ideal label matrix yy^T
```

### `visualization`

```python
def plot_training_curves(
    train_loss, val_loss,
    train_acc=None, val_acc=None,
    title="Training Curves",
    save_path=None,
) -> plt.Figure

def plot_kernel_matrix(
    K: np.ndarray,
    labels: np.ndarray | None = None,   # if set, sorts by class label
    title="Kernel Matrix",
    save_path=None,
) -> plt.Figure

def plot_gradient_variance_scaling(
    results: dict[int | float, float],
    xlabel="Circuit Depth",
    title="Gradient Variance Scaling",
    save_path=None,
) -> plt.Figure
    # Semi-log y-axis (ax.semilogy)

def plot_decision_boundary(
    predict_fn,                          # callable: X -> y_pred
    X: np.ndarray,
    y: np.ndarray,
    resolution: int = 80,
    title="Decision Boundary",
    save_path=None,
) -> plt.Figure
    # Projects X to 2D via PCA for visualization

def plot_benchmark_comparison(
    results_df,                          # DataFrame with "model" and metric columns
    metric: str = "accuracy",
    title="Quantum vs Classical Benchmark",
    save_path=None,
) -> plt.Figure
    # Horizontal bar chart; quantum models colored blue, classical salmon
```
