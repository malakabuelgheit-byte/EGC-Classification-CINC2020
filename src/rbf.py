"""RBF (radial basis function) network classifier, written in NumPy (Phase 2, Track A).

K-means places the hidden units, all units share one Gaussian width, and ridge regression solves the output
weights in one step (no backpropagation).

The inputs are compared by distance, so they should be scaled first (see src.tuning.build_pipeline).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.validation import check_is_fitted, validate_data


class RBFClassifier(ClassifierMixin, BaseEstimator):
    """Parameters
    n_centers    : number of hidden units (tuning range 20-400)
    width        : multiplier on the shared width (0.1-10, log scale)
    ridge        : L2 strength on the output weights (1e-4 to 10, log scale)
    class_weight : "balanced" gives rare classes more weight (as in Phase 1); None switches it off
    random_state : seed for K-means
    """

    def __init__(self, n_centers=100, width=1.0, ridge=1.0,
                 class_weight="balanced", random_state=42):
        self.n_centers = n_centers
        self.width = width
        self.ridge = ridge
        self.class_weight = class_weight
        self.random_state = random_state

    def _hidden(self, X):
        """Hidden activations: exp(-distance^2 / (2 * width^2)), one column per centre."""
        d2 = pairwise_distances(X, self.centers_, metric="sqeuclidean")
        return np.exp(-d2 / (2.0 * self.width_ ** 2))

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64)
        self.classes_, y_idx = np.unique(y, return_inverse=True)

        # 1. centres
        k = min(int(round(self.n_centers)), len(X))
        km = KMeans(n_clusters=k, n_init=1, random_state=self.random_state)
        self.centers_ = km.fit(X).cluster_centers_

        # 2. shared width
        spacing = 1.0
        if k > 1:
            d = pairwise_distances(self.centers_)
            np.fill_diagonal(d, np.inf)
            spacing = d.min(axis=1).mean()
        self.width_ = max(self.width * spacing, 1e-12)

        # 3. output weights: solve (H'SH + ridge*I) W = H'ST after centring, where
        #    T is one-hot and S holds the sample weights. Centring removes the bias
        #    from the system, so the bias itself is not penalised.
        H = self._hidden(X)
        T = np.eye(len(self.classes_))[y_idx]
        s = compute_sample_weight(self.class_weight, y)
        h_mean = np.average(H, axis=0, weights=s)
        t_mean = np.average(T, axis=0, weights=s)
        Hc, Tc = H - h_mean, T - t_mean
        A = Hc.T @ (Hc * s[:, None]) + self.ridge * np.eye(k)
        self.weights_ = np.linalg.solve(A, Hc.T @ (Tc * s[:, None]))
        self.bias_ = t_mean - h_mean @ self.weights_
        return self

    def decision_function(self, X):
        """Raw linear outputs, one column per class."""
        check_is_fitted(self)
        X = validate_data(self, X, dtype=np.float64, reset=False)
        return self._hidden(X) @ self.weights_ + self.bias_

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]

    def predict_proba(self, X):
        """Softmax of the raw outputs. These rank classes correctly (enough for
        ROC-AUC) but are not calibrated probabilities."""
        z = self.decision_function(X)
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)
