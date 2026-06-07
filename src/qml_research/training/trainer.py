"""VQCTrainer - training loop for variational quantum classifiers.

Uses PennyLane autograd (pennylane.numpy) with the parameter-shift rule.
Parameters must be pennylane.numpy arrays with requires_grad=True.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pennylane as qml
import pennylane.numpy as pnp
from sklearn.metrics import accuracy_score
from tqdm.auto import tqdm

from ..circuits.vqc import VQCClassifier
from .callbacks import BaseCallback, EarlyStopping


@dataclass
class TrainingHistory:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    grad_norms: list[float] = field(default_factory=list)
    n_epochs_run: int = 0

    def best_val_acc(self) -> float:
        return max(self.val_acc) if self.val_acc else 0.0

    def best_val_loss(self) -> float:
        return min(self.val_loss) if self.val_loss else float("inf")


_OPTIMIZER_MAP = {
    "adam": qml.AdamOptimizer,
    "sgd": qml.GradientDescentOptimizer,
    "nesterov": qml.NesterovMomentumOptimizer,
    "adagrad": qml.AdagradOptimizer,
    "rotosolve": qml.RotosolveOptimizer,
}


class VQCTrainer:
    """Trains a VQCClassifier using PennyLane optimizers.

    Args:
        model: The variational quantum classifier to train.
        optimizer: PennyLane optimizer name - "adam", "sgd", "nesterov", "adagrad", "rotosolve".
        learning_rate: Step size (ignored for "rotosolve").
        loss_fn: Loss function - "cross_entropy" or "mse".
        callbacks: Optional list of BaseCallback instances.
        verbose: Show tqdm progress bar.
    """

    def __init__(
        self,
        model: VQCClassifier,
        optimizer: str = "adam",
        learning_rate: float = 0.01,
        loss_fn: str = "cross_entropy",
        callbacks: list[BaseCallback] | None = None,
        verbose: bool = True,
    ):
        self.model = model
        self.optimizer_name = optimizer
        self.learning_rate = learning_rate
        self.loss_fn_name = loss_fn
        self.callbacks = callbacks or []
        self.verbose = verbose

        opt_cls = _OPTIMIZER_MAP.get(optimizer)
        if opt_cls is None:
            raise ValueError(f"Unknown optimizer '{optimizer}'. Options: {list(_OPTIMIZER_MAP)}")

        if optimizer == "rotosolve":
            self._opt = opt_cls()
        else:
            self._opt = opt_cls(stepsize=learning_rate)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        n_epochs: int = 50,
        batch_size: int | None = None,
    ) -> TrainingHistory:
        """Trains the model and returns a history of metrics per epoch.

        Args:
            X_train, y_train: Training data and labels.
            X_val, y_val: Validation data and labels.
            n_epochs: Maximum number of training epochs.
            batch_size: Mini-batch size. None uses the full training set.

        Returns:
            TrainingHistory with loss and accuracy curves.
        """
        history = TrainingHistory()
        params = pnp.array(self.model.init_params(), requires_grad=True)

        # Only compute grad_norm when GradientVarianceLogger is present (avoids extra circuit evals)
        from .callbacks import GradientVarianceLogger
        compute_grad_norm = any(isinstance(cb, GradientVarianceLogger) for cb in self.callbacks)

        for cb in self.callbacks:
            cb.on_train_begin()

        iterator = tqdm(range(n_epochs), desc=f"[{self.optimizer_name}]", disable=not self.verbose)

        for epoch in iterator:
            # Mini-batch or full-batch
            if batch_size is not None:
                idx = np.random.permutation(len(X_train))[:batch_size]
                X_batch, y_batch = X_train[idx], y_train[idx]
            else:
                X_batch, y_batch = X_train, y_train

            # Differentiable cost function closed over current batch
            cost_fn = self._make_cost_fn(X_batch, y_batch)

            if self.optimizer_name == "rotosolve":
                params = self._opt.step(cost_fn, params)
                train_loss = float(cost_fn(params))
                grad_norm = float("nan")
            else:
                params, train_loss = self._opt.step_and_cost(cost_fn, params)
                grad_norm = self._compute_grad_norm(cost_fn, params) if compute_grad_norm else float("nan")

            # Validation metrics (no gradient tracking needed)
            val_loss = float(self._make_cost_fn(X_val, y_val)(params))

            train_preds = self.model.predict(X_train, np.array(params))
            val_preds = self.model.predict(X_val, np.array(params))
            train_acc = float(accuracy_score(y_train, train_preds))
            val_acc = float(accuracy_score(y_val, val_preds))

            history.train_loss.append(float(train_loss))
            history.val_loss.append(val_loss)
            history.train_acc.append(train_acc)
            history.val_acc.append(val_acc)
            history.grad_norms.append(grad_norm)
            history.n_epochs_run = epoch + 1

            logs = {
                "train_loss": float(train_loss),
                "val_loss": val_loss,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "grad_norm": grad_norm,
                "params": np.array(params),
            }

            if self.verbose:
                iterator.set_postfix(
                    loss=f"{float(train_loss):.4f}",
                    val_acc=f"{val_acc:.3f}",
                )

            stop = False
            for cb in self.callbacks:
                cb.on_epoch_end(epoch, logs)
                if isinstance(cb, EarlyStopping) and cb.stop_training:
                    stop = True

            if stop:
                if self.verbose:
                    print(f"  Early stopping en epoch {epoch + 1}")
                break

        for cb in self.callbacks:
            cb.on_train_end()

        # Store final parameters for retrieval via trainer.final_params
        self._final_params = np.array(params)
        return history

    def _make_cost_fn(self, X: np.ndarray, y: np.ndarray):
        """Returns a cost function differentiable with respect to params."""
        model_circuit = self.model._circuit
        measurement = self.model.measurement
        loss_name = self.loss_fn_name

        def cost(params):
            losses = []
            for xi, yi in zip(X, y):
                out = model_circuit(xi, params)
                if isinstance(out, (list, tuple)):
                    raw = out[0]
                else:
                    raw = out

                if measurement == "expval":
                    prob1 = (1 - raw) / 2  # expval in [-1,1] -> prob in [0,1]
                else:
                    prob1 = raw

                if loss_name == "cross_entropy":
                    eps = 1e-8
                    loss_i = -(yi * pnp.log(prob1 + eps) + (1 - yi) * pnp.log(1 - prob1 + eps))
                else:  # mse
                    target = 1.0 if yi == 1 else -1.0
                    loss_i = (raw - target) ** 2

                losses.append(loss_i)

            return pnp.mean(pnp.stack(losses))

        return cost

    def _compute_grad_norm(self, cost_fn, params) -> float:
        """Computes the L2 norm of the gradient of cost_fn at params."""
        try:
            grad = qml.grad(cost_fn)(params)
            return float(pnp.linalg.norm(grad))
        except Exception:
            return float("nan")

    @property
    def final_params(self) -> np.ndarray | None:
        return getattr(self, "_final_params", None)
