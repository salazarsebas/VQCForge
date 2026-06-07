"""Evaluation metrics for quantum and classical classifiers."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def classification_report_quantum(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict:
    report = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    if y_proba is not None and len(np.unique(y_true)) == 2:
        proba = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
        report["auc_roc"] = float(roc_auc_score(y_true, proba))
    return report


def kernel_target_alignment(K: np.ndarray, y: np.ndarray) -> float:
    """Kernel-target alignment: measures alignment of K with the ideal label matrix yy^T."""
    y = y.astype(float)
    y_centered = y - y.mean()
    T = np.outer(y_centered, y_centered)
    kta = np.sum(K * T) / (np.linalg.norm(K, "fro") * np.linalg.norm(T, "fro") + 1e-10)
    return float(kta)
