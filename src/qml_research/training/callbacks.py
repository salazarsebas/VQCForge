"""Callbacks for the VQC training loop."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseCallback(ABC):
    @abstractmethod
    def on_epoch_end(self, epoch: int, logs: dict) -> None:
        """Called at the end of each epoch with the current metrics dict."""

    def on_train_begin(self, logs: dict | None = None) -> None:
        pass

    def on_train_end(self, logs: dict | None = None) -> None:
        pass


class EarlyStopping(BaseCallback):
    """Stops training when a monitored metric stops improving."""

    def __init__(
        self,
        patience: int = 10,
        monitor: str = "val_loss",
        min_delta: float = 1e-4,
        mode: str = "min",
    ):
        self.patience = patience
        self.monitor = monitor
        self.min_delta = min_delta
        self.mode = mode
        self.best: float | None = None
        self.wait = 0
        self.stop_training = False

    def on_train_begin(self, logs: dict | None = None) -> None:
        self.best = None
        self.wait = 0
        self.stop_training = False

    def on_epoch_end(self, epoch: int, logs: dict) -> None:
        value = logs.get(self.monitor)
        if value is None:
            return

        if self.best is None:
            self.best = value
            return

        improved = (value < self.best - self.min_delta) if self.mode == "min" else (value > self.best + self.min_delta)

        if improved:
            self.best = value
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stop_training = True


class GradientVarianceLogger(BaseCallback):
    """Logs gradient norm per epoch; enables grad_norm computation in VQCTrainer."""

    def __init__(self):
        self.grad_norms: list[float] = []

    def on_train_begin(self, logs: dict | None = None) -> None:
        self.grad_norms = []

    def on_epoch_end(self, epoch: int, logs: dict) -> None:
        grad_norm = logs.get("grad_norm")
        if grad_norm is not None:
            self.grad_norms.append(float(grad_norm))


class ModelCheckpoint(BaseCallback):
    """Saves the best circuit parameters seen during training."""

    def __init__(self, monitor: str = "val_acc", mode: str = "max"):
        self.monitor = monitor
        self.mode = mode
        self.best: float | None = None
        self.best_params: np.ndarray | None = None

    def on_train_begin(self, logs: dict | None = None) -> None:
        self.best = None
        self.best_params = None

    def on_epoch_end(self, epoch: int, logs: dict) -> None:
        value = logs.get(self.monitor)
        params = logs.get("params")
        if value is None or params is None:
            return

        improved = (self.best is None) or (
            (value > self.best) if self.mode == "max" else (value < self.best)
        )
        if improved:
            self.best = value
            self.best_params = np.array(params)
