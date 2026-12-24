"""Track B: quick checks for the hand-written clustering methods and ANFIS (run: pytest tests/test_track_b.py)."""
import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from src.clustering import SOM, FuzzyCMeans, knee, score_partition

X, Y = make_blobs(600, centers=4, n_features=5, cluster_std=1.0, random_state=0)


def test_fcm_with_m_near_1_matches_kmeans():
    km = KMeans(4, n_init=10, random_state=0).fit(X)
    f = FuzzyCMeans(4, m=1.1).fit(X)
    assert adjusted_rand_score(km.labels_, f.labels_) > 0.95
    assert np.allclose(f.u_.sum(1), 1)


def test_fcm_larger_m_is_fuzzier():
    pcs = [FuzzyCMeans(4, m=m).fit(X).partition_coefficient_ for m in (1.5, 2.0, 3.0)]
    assert pcs[0] > pcs[1] > pcs[2] >= 1 / 4 - 1e-9


def test_som_learns_and_orders():
    s = SOM(6, 6, n_epochs=10).fit(X)
    assert s.qe_history_[-1] < s.qe_history_[0]
    assert s.topographic_error(X) < 0.5
    assert s.u_matrix().shape == (6, 6)
    assert set(s.predict(X)) <= set(range(36))


def test_score_partition_handles_dbscan_noise():
    lab = Y.copy(); lab[:50] = -1
    r = score_partition(X, lab, Y)
    assert r["n_clusters"] == 4 and abs(r["noise_frac"] - 50 / 600) < 1e-9


def test_knee_finds_the_bend():
    v = np.r_[np.linspace(0, 1, 90), np.linspace(1.5, 10, 10)]
    assert 85 <= knee(v) <= 92


def test_anfis_api_and_rule_count():
    torch = pytest.importorskip("torch")
    from src.anfis import ANFISClassifier
    Xs = X[:, :3]; ys = np.array(list("abcd"))[Y]
    m = ANFISClassifier(n_mfs=2, max_epochs=40, patience=10).fit(Xs, ys)
    p = m.predict_proba(Xs)
    assert p.shape == (600, 4) and np.allclose(p.sum(1), 1, atol=1e-5)
    assert len(m.rule_index_) == 2 ** 3
    assert (m.predict(Xs) == ys).mean() > 0.9
    assert len(m.rule_table(Xs)) == 8
