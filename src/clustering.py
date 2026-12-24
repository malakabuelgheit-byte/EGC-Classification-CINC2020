"""Phase 2, Track B: clustering methods and the shared data spaces they run on.

Hand-written (NumPy) so every line can be explained:
    FuzzyCMeans   Bezdek's fuzzy c-means (alternating membership / centre updates)
    SOM           Kohonen self-organising map, online competitive learning with a shrinking Gaussian neighbourhood
sklearn is used for the three standard ones (AgglomerativeClustering, KMeans, DBSCAN).

Labels are NEVER used to form clusters, only to score them afterwards (ARI, NMI).
The one exception is the LDA space itself: LDA is fit with class labels, so clusters found there are not fully
unsupervised. To keep the plots out-of-sample, LDA is fit on training records OUTSIDE the 2,000-record subsample.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (adjusted_rand_score, davies_bouldin_score, normalized_mutual_info_score,
                             silhouette_score)

from .evaluate import load_task, train_part
from .loaders import DATA_DIR
from .reduction import preprocess_fit

SEED = 42


# ------------------------------------------------------------------ data spaces
def load_spaces(n_pca: int = 10, n_lda: int = 5) -> dict:
    """The shared 2,000-record training subsample in two spaces.

    Preprocessing (median impute, standardise, clip at +-5 sd) and PCA are fit on the whole training 80%.
    LDA is fit on the training records outside the subsample (it uses labels).
    Returns dict(ids, y, Z (131-d preprocessed), PCA10, LDA5, pca, lda).
    """
    X, y, splits = load_task()
    Xtr, ytr = train_part(X, y, splits)
    sub = json.loads((DATA_DIR / "subsample_ids.json").read_text())
    rest = Xtr.index.difference(pd.Index(sub))
    prep = preprocess_fit(Xtr)
    Ztr = prep.transform(Xtr)
    Zs = prep.transform(Xtr.loc[sub])
    pca = PCA(n_components=n_pca, random_state=SEED).fit(Ztr)
    lda = LinearDiscriminantAnalysis(n_components=n_lda).fit(prep.transform(Xtr.loc[rest]), ytr.loc[rest])
    return {"ids": list(sub), "y": ytr.loc[sub].to_numpy(), "Z": Zs,
            "PCA10": pca.transform(Zs), "LDA5": lda.transform(Zs), "pca": pca, "lda": lda,
            "feature_names": list(X.columns)}


# ------------------------------------------------------------------ fuzzy c-means
class FuzzyCMeans(BaseEstimator, ClusterMixin):
    """Fuzzy c-means (Bezdek 1981).

    Minimises J = sum_i sum_k u_ik^m ||x_i - c_k||^2 subject to sum_k u_ik = 1.
    Alternating updates:
        c_k  = sum_i u_ik^m x_i / sum_i u_ik^m
        u_ik = 1 / sum_j (d_ik / d_ij)^(2/(m-1))
    m > 1 is the fuzzifier: m -> 1 gives hard K-means assignments, larger m gives softer memberships.
    """

    def __init__(self, n_clusters=6, m=2.0, max_iter=300, tol=1e-5, random_state=SEED):
        self.n_clusters, self.m, self.max_iter, self.tol, self.random_state = n_clusters, m, max_iter, tol, random_state

    def _memberships(self, X, C):
        d = np.sqrt(((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)) + 1e-12      # (n, k) distances
        p = 2.0 / (self.m - 1.0)
        # u_ik = 1 / sum_j (d_ik/d_ij)^p, written in a numerically safe form
        inv = d ** (-p)
        return inv / inv.sum(1, keepdims=True)

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        rng = np.random.default_rng(self.random_state)
        U = rng.random((len(X), self.n_clusters)); U /= U.sum(1, keepdims=True)
        self.objective_ = []
        for it in range(self.max_iter):
            W = U ** self.m
            C = (W.T @ X) / W.sum(0)[:, None]
            U_new = self._memberships(X, C)
            d2 = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
            self.objective_.append(float(((U_new ** self.m) * d2).sum()))
            done = np.abs(U_new - U).max() < self.tol
            U = U_new
            if done:
                break
        self.cluster_centers_, self.u_, self.n_iter_ = C, U, it + 1
        self.labels_ = U.argmax(1)
        return self

    def predict(self, X):
        return self._memberships(np.asarray(X, float), self.cluster_centers_).argmax(1)

    @property
    def partition_coefficient_(self):
        """PC = (1/n) sum_i sum_k u_ik^2, in [1/k, 1]; 1 = crisp partition, 1/k = completely fuzzy."""
        return float((self.u_ ** 2).sum() / len(self.u_))

    @property
    def partition_entropy_(self):
        """PE = -(1/n) sum u log u, in [0, log k]; 0 = crisp."""
        return float(-(self.u_ * np.log(self.u_ + 1e-12)).sum() / len(self.u_))


# ------------------------------------------------------------------ self-organising map
class SOM(BaseEstimator, ClusterMixin):
    """Kohonen self-organising map on a rows x cols rectangular grid (competitive learning).

    For each sample x (random order, n_epochs passes):
        BMU  b = argmin_j ||x - w_j||                      (the winning node)
        w_j += lr(t) * h_bj(t) * (x - w_j)                 for every node j
        h_bj = exp(-||r_b - r_j||^2 / (2 sigma(t)^2))      (Gaussian neighbourhood on the grid)
    lr and sigma decay exponentially, so the map first orders itself globally, then fine-tunes locally.
    Weights are initialised on the plane of the first two principal components (deterministic, faster ordering).
    """

    def __init__(self, rows=10, cols=10, n_epochs=20, lr0=0.5, lr_end=0.01, sigma0=None, sigma_end=0.5,
                 random_state=SEED):
        self.rows, self.cols, self.n_epochs, self.lr0, self.lr_end = rows, cols, n_epochs, lr0, lr_end
        self.sigma0, self.sigma_end, self.random_state = sigma0, sigma_end, random_state

    def _grid(self):
        r, c = np.meshgrid(np.arange(self.rows), np.arange(self.cols), indexing="ij")
        return np.c_[r.ravel(), c.ravel()].astype(float)

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        rng = np.random.default_rng(self.random_state)
        G = self._grid()
        # PCA-plane initialisation
        mu = X.mean(0)
        _, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
        span = s[:2] / np.sqrt(len(X))
        a = np.linspace(-2, 2, self.rows)[:, None, None] * span[0] * Vt[0]
        b = np.linspace(-2, 2, self.cols)[None, :, None] * span[1] * Vt[1]
        W = (mu + a + b).reshape(-1, X.shape[1])
        sigma0 = self.sigma0 or max(self.rows, self.cols) / 2
        T = self.n_epochs * len(X)
        self.qe_history_, t = [], 0
        for ep in range(self.n_epochs):
            for i in rng.permutation(len(X)):
                frac = t / T
                lr = self.lr0 * (self.lr_end / self.lr0) ** frac
                sig = sigma0 * (self.sigma_end / sigma0) ** frac
                bmu = np.argmin(((W - X[i]) ** 2).sum(1))
                h = np.exp(-((G - G[bmu]) ** 2).sum(1) / (2 * sig ** 2))
                W += lr * h[:, None] * (X[i] - W)
                t += 1
            self.weights_ = W
            self.qe_history_.append(self.quantization_error(X))
        self.grid_ = G
        self.labels_ = self.predict(X)
        return self

    def predict(self, X):
        """Index of the best-matching unit (BMU) for each row."""
        X = np.asarray(X, float)
        d = ((X[:, None, :] - self.weights_[None, :, :]) ** 2).sum(-1)
        return d.argmin(1)

    def quantization_error(self, X):
        """Mean distance from each sample to its BMU weight vector."""
        X = np.asarray(X, float)
        d = np.sqrt(((X[:, None, :] - self.weights_[None, :, :]) ** 2).sum(-1))
        return float(d.min(1).mean())

    def topographic_error(self, X):
        """Share of samples whose 1st and 2nd BMUs are not neighbours on the grid (lower = better ordered)."""
        X = np.asarray(X, float)
        d = ((X[:, None, :] - self.weights_[None, :, :]) ** 2).sum(-1)
        two = np.argsort(d, 1)[:, :2]
        gd = np.abs(self.grid_[two[:, 0]] - self.grid_[two[:, 1]]).sum(1)
        return float((gd > 1).mean())

    def u_matrix(self):
        """Mean distance of each node's weight vector to its 4-neighbours (high = cluster border)."""
        W = self.weights_.reshape(self.rows, self.cols, -1)
        U = np.zeros((self.rows, self.cols))
        for r in range(self.rows):
            for c in range(self.cols):
                nb = [W[rr, cc] for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                      if 0 <= rr < self.rows and 0 <= cc < self.cols]
                U[r, c] = np.mean([np.linalg.norm(W[r, c] - v) for v in nb])
        return U


# ------------------------------------------------------------------ scoring
def score_partition(X, labels, y, seconds: float | None = None) -> dict:
    """Internal (silhouette, Davies-Bouldin; on the clustered points, noise excluded) and external
    (ARI, NMI vs true class; noise counted as its own group) scores for one partition."""
    labels = np.asarray(labels)
    core = labels != -1
    k = len(set(labels[core]))
    out = {"n_clusters": k, "noise_frac": float((~core).mean()),
           "largest_cluster_frac": float(pd.Series(labels[core]).value_counts(normalize=True).max()) if core.any() else np.nan,
           "ari": adjusted_rand_score(y, labels), "nmi": normalized_mutual_info_score(y, labels)}
    if 2 <= k < core.sum():
        out["silhouette"] = float(silhouette_score(X[core], labels[core]))
        out["davies_bouldin"] = float(davies_bouldin_score(X[core], labels[core]))
    else:
        out["silhouette"] = out["davies_bouldin"] = np.nan
    if seconds is not None:
        out["runtime_s"] = seconds
    return out


def timed(fn):
    t = time.perf_counter(); r = fn(); return r, time.perf_counter() - t


def kdistance(X, k: int) -> np.ndarray:
    """Sorted distance of every point to its k-th nearest neighbour (DBSCAN eps heuristic)."""
    from sklearn.neighbors import NearestNeighbors
    d, _ = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    return np.sort(d[:, -1])


def knee(values: np.ndarray) -> int:
    """Index of the point farthest from the straight line joining the first and last points (the 'knee')."""
    v = np.asarray(values, float); n = len(v)
    x = np.linspace(0, 1, n); yv = (v - v.min()) / (v.max() - v.min() + 1e-12)
    return int(np.argmax(np.abs(yv - x)))
