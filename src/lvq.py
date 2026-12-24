"""LVQ1 (learning vector quantisation) classifier, written in NumPy (Phase 2, Track C).

Each class gets a few prototypes, placed by K-means inside that class. Training visits the records one at a
time: the nearest prototype moves toward a record of its own class and away from a record of another class.
The step size shrinks linearly to 0. A record is classified by its nearest prototype.

The inputs are compared by distance, so they should be scaled first (see src.tuning.build_pipeline).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans


def move(w: np.ndarray, x: np.ndarray, same_class: bool, a: float) -> np.ndarray:
    """One LVQ1 update: w + a(x - w) if the classes match, w - a(x - w) if not."""
    step = a * (x - w)
    return w + step if same_class else w - step


def _sq_dists(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Squared distance from every row of X to every row of W."""
    D = (X ** 2).sum(1)[:, None] + (W ** 2).sum(1)[None, :] - 2 * X @ W.T
    return np.maximum(D, 0.0)


class LVQClassifier(ClassifierMixin, BaseEstimator):
    """`n_prototypes` per class (fewer if a class has fewer records), initial step `learning_rate`."""

    def __init__(self, n_prototypes: int = 5, learning_rate: float = 0.05, epochs: int = 20,
                 random_state: int = 42):
        self.n_prototypes = n_prototypes
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.classes_ = np.unique(y)
        W, labels = [], []
        for c in self.classes_:
            Xc = X[y == c]
            k = min(self.n_prototypes, len(Xc))
            km = KMeans(k, n_init=1, random_state=self.random_state).fit(Xc)
            W.append(km.cluster_centers_)
            labels += [c] * k
        W, labels = np.vstack(W), np.array(labels)

        rng = np.random.default_rng(self.random_state)
        total, step = self.epochs * len(X), 0
        for _ in range(self.epochs):
            for i in rng.permutation(len(X)):
                diff = W - X[i]
                j = np.einsum("ij,ij->i", diff, diff).argmin()
                W[j] = move(W[j], X[i], labels[j] == y[i], self.learning_rate * (1 - step / total))
                step += 1

        self.prototypes_, self.prototype_labels_ = W, labels
        self.scale_ = float(_sq_dists(X, W).min(1).mean()) or 1.0
        return self

    def predict_proba(self, X):
        """Softmax of minus the squared distance to each class's nearest prototype, over `scale_`.
        These are scores for ranking (ROC-AUC), not calibrated probabilities."""
        D = _sq_dists(np.asarray(X, float), self.prototypes_)
        per_class = np.column_stack([D[:, self.prototype_labels_ == c].min(1) for c in self.classes_])
        P = np.exp(-(per_class - per_class.min(1, keepdims=True)) / self.scale_)
        return P / P.sum(1, keepdims=True)

    def predict(self, X):
        P = self.predict_proba(X)
        return self.classes_[P.argmax(1)]
