"""Dataset loading, preprocessing, and splitting for QML experiments.

Features are normalized to a configurable range (default: [-pi, pi]) suitable
for angle-based encodings. Optional PCA reduction targets the desired qubit count.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.datasets import (
    fetch_openml,
    load_breast_cancer,
    load_iris,
    load_wine,
    make_circles,
    make_moons,
)
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler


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
    preprocessing_info: dict = field(default_factory=dict)

    @property
    def n_train(self) -> int:
        return len(self.X_train)

    @property
    def n_val(self) -> int:
        return len(self.X_val)

    @property
    def n_test(self) -> int:
        return len(self.X_test)


class DatasetLoader:
    SUPPORTED = ["iris", "wine", "breast_cancer", "mnist_2class", "moons", "circles"]

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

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
    ) -> DatasetSplit:
        """Loads, preprocesses, and splits a dataset.

        Args:
            name: Dataset name - must be one of SUPPORTED.
            n_features: If set, applies PCA to reduce to this many features.
            n_samples: If set, randomly subsamples to this many examples.
            binary: Keep only the first two classes (labels 0 and 1).
            test_size: Fraction of total data reserved for test.
            val_size: Fraction of total data reserved for validation.
            normalize: Apply StandardScaler then MinMaxScaler to feature_range.
            feature_range: Target value range after normalization.
        """
        if name not in self.SUPPORTED:
            raise ValueError(f"Dataset '{name}' is not supported. Options: {self.SUPPORTED}")

        loaders = {
            "iris": self._load_iris,
            "wine": self._load_wine,
            "breast_cancer": self._load_breast_cancer,
            "mnist_2class": self._load_mnist_2class,
            "moons": self._load_moons,
            "circles": self._load_circles,
        }
        X, y = loaders[name]()

        if binary and len(np.unique(y)) > 2:
            mask = y < 2
            X, y = X[mask], y[mask]

        if n_samples is not None and n_samples < len(X):
            rng = np.random.default_rng(self.random_state)
            idx = rng.choice(len(X), n_samples, replace=False)
            X, y = X[idx], y[idx]

        preprocessing_info: dict = {}

        if n_features is not None and n_features < X.shape[1]:
            pca = PCA(n_components=n_features, random_state=self.random_state)
            X = pca.fit_transform(X)
            preprocessing_info["pca_explained_variance"] = float(
                pca.explained_variance_ratio_.sum()
            )
            preprocessing_info["pca_n_components"] = n_features

        if normalize:
            scaler_std = StandardScaler()
            X = scaler_std.fit_transform(X)
            scaler_mm = MinMaxScaler(feature_range=feature_range)
            X = scaler_mm.fit_transform(X)
            preprocessing_info["normalized"] = True
            preprocessing_info["feature_range"] = feature_range

        # Split: train / (val + test) with stratification
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y,
            test_size=(val_size + test_size),
            random_state=self.random_state,
            stratify=y,
        )
        # Split the held-out block into val and test
        relative_test = test_size / (val_size + test_size)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=relative_test,
            random_state=self.random_state,
            stratify=y_temp,
        )

        return DatasetSplit(
            X_train=X_train.astype(np.float64),
            X_val=X_val.astype(np.float64),
            X_test=X_test.astype(np.float64),
            y_train=y_train.astype(int),
            y_val=y_val.astype(int),
            y_test=y_test.astype(int),
            n_features=X.shape[1],
            n_classes=len(np.unique(y)),
            name=name,
            preprocessing_info=preprocessing_info,
        )

    def _load_iris(self) -> tuple[np.ndarray, np.ndarray]:
        data = load_iris()
        return data.data, data.target

    def _load_wine(self) -> tuple[np.ndarray, np.ndarray]:
        data = load_wine()
        return data.data, data.target

    def _load_breast_cancer(self) -> tuple[np.ndarray, np.ndarray]:
        data = load_breast_cancer()
        return data.data, data.target

    def _load_mnist_2class(
        self,
        digits: tuple[int, int] = (3, 6),
    ) -> tuple[np.ndarray, np.ndarray]:
        mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
        X, y = mnist.data, mnist.target.astype(int)
        mask = (y == digits[0]) | (y == digits[1])
        X, y = X[mask], y[mask]
        y = (y == digits[1]).astype(int)
        return X / 255.0, y

    def _load_moons(self, n_samples: int = 300, noise: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
        return make_moons(n_samples=n_samples, noise=noise, random_state=self.random_state)

    def _load_circles(self, n_samples: int = 300, noise: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
        return make_circles(n_samples=n_samples, noise=noise, random_state=self.random_state)
