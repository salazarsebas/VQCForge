"""Visualization utilities for QML experiments."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA


def plot_training_curves(
    train_loss: list[float],
    val_loss: list[float],
    train_acc: list[float] | None = None,
    val_acc: list[float] | None = None,
    title: str = "Training Curves",
    save_path: str | None = None,
) -> plt.Figure:
    n_plots = 2 if (train_acc is not None) else 1
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    axes[0].plot(train_loss, label="Train")
    axes[0].plot(val_loss, label="Val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()

    if train_acc is not None:
        axes[1].plot(train_acc, label="Train")
        axes[1].plot(val_acc, label="Val")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].set_title("Accuracy")
        axes[1].legend()

    fig.suptitle(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_kernel_matrix(
    K: np.ndarray,
    labels: np.ndarray | None = None,
    title: str = "Kernel Matrix",
    save_path: str | None = None,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 5))
    if labels is not None:
        order = np.argsort(labels)
        K = K[order][:, order]
    sns.heatmap(K, ax=ax, cmap="viridis", vmin=0, vmax=1, square=True, cbar=True)
    ax.set_title(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_gradient_variance_scaling(
    results: dict[int | float, float],
    xlabel: str = "Circuit Depth",
    title: str = "Gradient Variance Scaling",
    save_path: str | None = None,
) -> plt.Figure:
    keys = sorted(results.keys())
    vals = [results[k] for k in keys]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(keys, vals, "o-")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Gradient Variance")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_decision_boundary(
    predict_fn,
    X: np.ndarray,
    y: np.ndarray,
    resolution: int = 80,
    title: str = "Decision Boundary",
    save_path: str | None = None,
) -> plt.Figure:
    """Projects X to 2D via PCA and plots the decision boundary."""
    pca = PCA(n_components=2)
    X2d = pca.fit_transform(X)

    x_min, x_max = X2d[:, 0].min() - 0.5, X2d[:, 0].max() + 0.5
    y_min, y_max = X2d[:, 1].min() - 0.5, X2d[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution),
    )
    grid_2d = np.c_[xx.ravel(), yy.ravel()]
    grid_orig = pca.inverse_transform(grid_2d)

    Z = predict_fn(grid_orig).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.contourf(xx, yy, Z, alpha=0.3, cmap="RdBu")
    ax.scatter(X2d[:, 0], X2d[:, 1], c=y, cmap="RdBu", edgecolors="k", s=30)
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_benchmark_comparison(
    results_df,
    metric: str = "accuracy",
    title: str = "Quantum vs Classical Benchmark",
    save_path: str | None = None,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    results_df_sorted = results_df.sort_values(metric, ascending=True)
    colors = ["steelblue" if "Quantum" in str(m) else "salmon" for m in results_df_sorted["model"]]
    ax.barh(results_df_sorted["model"], results_df_sorted[metric], color=colors)
    ax.set_xlabel(metric.capitalize())
    ax.set_title(title)
    ax.set_xlim(0, 1)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
