"""Classical ML baselines for comparison against quantum models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


class ClassicalBaselines:
    """Trains and evaluates classical ML models for comparison against VQC."""

    def __init__(self, random_state: int = 42, n_quantum_params: int | None = None):
        self.random_state = random_state
        self.n_quantum_params = n_quantum_params

    def get_models(self) -> dict[str, BaseEstimator]:
        models = {
            "SVM-RBF": SVC(kernel="rbf", probability=True, random_state=self.random_state),
            "SVM-Linear": SVC(kernel="linear", probability=True, random_state=self.random_state),
            "LogReg": LogisticRegression(max_iter=1000, random_state=self.random_state),
            "RF": RandomForestClassifier(n_estimators=100, random_state=self.random_state),
            "MLP-Small": MLPClassifier(
                hidden_layer_sizes=(8, 4),
                max_iter=500,
                random_state=self.random_state,
            ),
        }
        if self.n_quantum_params is not None:
            # MLP with approximately the same parameter count as the VQC
            models["MLP-Matched"] = self._matched_mlp(self.n_quantum_params)
        return models

    def _matched_mlp(self, n_params: int) -> MLPClassifier:
        """Builds an MLP with approximately n_params trainable parameters."""
        # Heuristic: hidden layer of size sqrt(n_params)
        h = max(4, int(n_params**0.5))
        return MLPClassifier(
            hidden_layer_sizes=(h,),
            max_iter=500,
            random_state=self.random_state,
        )

    def fit_all(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> dict[str, BaseEstimator]:
        models = self.get_models()
        fitted = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            fitted[name] = model
        return fitted

    def evaluate_all(
        self,
        fitted_models: dict[str, BaseEstimator],
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> pd.DataFrame:
        rows = []
        for name, model in fitted_models.items():
            y_pred = model.predict(X_test)
            row = {
                "model": name,
                "accuracy": accuracy_score(y_test, y_pred),
                "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            }
            if hasattr(model, "predict_proba") and len(np.unique(y_test)) == 2:
                y_proba = model.predict_proba(X_test)[:, 1]
                row["auc_roc"] = roc_auc_score(y_test, y_proba)
            rows.append(row)
        return pd.DataFrame(rows).set_index("model")

    def parameter_count(self, model: BaseEstimator) -> int:
        """Counts trainable parameters in a fitted scikit-learn model."""
        total = 0
        if hasattr(model, "coefs_"):
            for w in model.coefs_:
                total += w.size
        if hasattr(model, "intercepts_"):
            for b in model.intercepts_:
                total += b.size
        if hasattr(model, "coef_"):
            total += model.coef_.size
        if hasattr(model, "intercept_"):
            total += model.intercept_.size
        if hasattr(model, "dual_coef_"):
            total += model.dual_coef_.size
        return total
