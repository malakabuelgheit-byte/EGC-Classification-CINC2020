"""LVQ1 classifier tests on a synthetic 3-class problem (no dataset needed)."""
import numpy as np
import pytest

from src.lvq import LVQClassifier, move


@pytest.fixture()
def blobs():
    """3 well-separated 2-D classes, 60 records each."""
    rng = np.random.default_rng(0)
    centres = np.array([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]])
    X = np.vstack([c + rng.normal(size=(60, 2)) for c in centres])
    y = np.repeat(np.array(["A", "B", "C"]), 60)
    return X, y


def test_move_toward_and_away():
    w, x = np.array([0.0]), np.array([1.0])
    assert move(w, x, True, 0.1)[0] == pytest.approx(0.1)
    assert move(w, x, False, 0.1)[0] == pytest.approx(-0.1)


def test_learns_separable_classes(blobs):
    X, y = blobs
    assert (LVQClassifier().fit(X, y).predict(X) == y).mean() > 0.95


def test_proba_is_valid_and_agrees_with_predict(blobs):
    X, y = blobs
    m = LVQClassifier().fit(X, y)
    P = m.predict_proba(X)
    assert P.shape == (len(X), 3)
    np.testing.assert_allclose(P.sum(1), 1)
    assert (m.classes_[P.argmax(1)] == m.predict(X)).all()


def test_same_seed_same_prototypes(blobs):
    X, y = blobs
    np.testing.assert_array_equal(LVQClassifier().fit(X, y).prototypes_,
                                  LVQClassifier().fit(X, y).prototypes_)


def test_small_class_gets_fewer_prototypes(blobs):
    X, y = blobs
    keep = np.r_[0:60, 60:120, 120:123]          # class C keeps 3 records
    m = LVQClassifier(n_prototypes=10).fit(X[keep], y[keep])
    assert (m.prototype_labels_ == "C").sum() == 3
