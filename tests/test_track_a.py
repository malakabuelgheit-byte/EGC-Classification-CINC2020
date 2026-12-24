"""Track A: RBF and Elman network tests on synthetic data (no dataset needed)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.utils.class_weight import compute_sample_weight

from src.rbf import RBFClassifier
from src.selection import make_inner_task
from src.tuning import SPACES, build_pipeline, run_search


@pytest.fixture()
def ring():
    """An inner disc inside an outer ring (300 and 100 records): no straight line separates them."""
    rng = np.random.default_rng(42)
    r = np.r_[rng.normal(1, 0.25, 300), rng.normal(3, 0.3, 100)]
    angle = rng.uniform(0, 2 * np.pi, 400)
    return np.c_[r * np.cos(angle), r * np.sin(angle)], np.repeat(["inner", "outer"], [300, 100])


# ------------------------------------------------------------------ RBF network
@pytest.mark.parametrize("class_weight", [None, "balanced"])
def test_rbf_weights_match_sklearn_ridge(ring, class_weight):
    X, y = ring
    m = RBFClassifier(n_centers=20, ridge=0.1, class_weight=class_weight).fit(X, y)
    ref = Ridge(alpha=0.1).fit(m._hidden(X), (y[:, None] == m.classes_).astype(float),
                               sample_weight=compute_sample_weight(class_weight, y))
    np.testing.assert_allclose(m.weights_.T, ref.coef_, atol=1e-6)
    np.testing.assert_allclose(m.bias_, ref.intercept_, atol=1e-6)


def test_rbf_solves_the_ring_with_valid_probabilities(ring):
    X, y = ring
    m = RBFClassifier(n_centers=20).fit(X, y)
    P = m.predict_proba(X)
    assert m.score(X, y) > 0.95
    np.testing.assert_allclose(P.sum(1), 1)
    assert (m.classes_[P.argmax(1)] == m.predict(X)).all()


def test_rbf_uses_at_most_one_centre_per_record(ring):
    X, y = ring
    keep = np.r_[0:10, 300:310]
    assert len(RBFClassifier(n_centers=400).fit(X[keep], y[keep]).centers_) == 20


def test_rbf_works_with_the_track_c_tuner(ring):
    X, y = pd.DataFrame(ring[0], columns=["a", "b"]), pd.Series(ring[1])
    assert isinstance(build_pipeline("rbf", {"n_centers": 20}, ["a", "b"]).fit(X, y)["clf"], RBFClassifier)
    runs = run_search("rbf", "random", 0, make_inner_task(X, y, 3).fold_data, n=3, rounds=2)
    assert len(runs) == 6 and runs.cv_f1.between(0, 1).all()
    assert set(SPACES["rbf"]) <= set(RBFClassifier().get_params())


# ------------------------------------------------------------------ Elman network
def test_elman_loop_matches_pytorch_rnn():
    torch = pytest.importorskip("torch")
    from src.elman import _ElmanNet
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(0)
        net, rnn = _ElmanNet(8, 35, 16, 6, 0.0), torch.nn.RNN(8, 16, batch_first=True)
        steps, other = torch.randn(5, 12, 8), torch.randn(5, 35)
        rnn.weight_ih_l0.copy_(net.inp.weight)
        rnn.bias_ih_l0.copy_(net.inp.bias)
        rnn.weight_hh_l0.copy_(net.back.weight)
        rnn.bias_hh_l0.zero_()
        expected = net.out(torch.cat([rnn(steps)[1][0], other], 1))
        assert torch.allclose(net(steps, other), expected, atol=1e-5)


def test_elman_learns_and_repeats_with_the_same_seed():
    pytest.importorskip("torch")
    from src.elman import ElmanClassifier
    rng = np.random.default_rng(0)
    y = np.repeat(["A", "B", "C"], 80)
    X = rng.normal(size=(240, 7))                     # 3 steps x 2 features, and 1 other feature
    X[:, 0] += 4 * (y == "B")                         # B shows in the first step, C only in the other feature
    X[:, 6] += 4 * (y == "C")
    make = lambda: ElmanClassifier([[0, 1], [2, 3], [4, 5]], n_hidden=8, lr=0.01, max_epochs=40)
    m = make().fit(X, y)
    P = m.predict_proba(X)
    assert m.score(X, y) > 0.9
    assert m.other_idx_.tolist() == [6]
    np.testing.assert_allclose(P.sum(1), 1)
    np.testing.assert_array_equal(P, make().fit(X, y).predict_proba(X))


def test_lead_columns_follow_the_lead_order():
    pytest.importorskip("torch")
    from src.elman import LEAD_FEATURES, LEADS, lead_columns
    names = ["age"] + [f"{lead}_{f}" for f in LEAD_FEATURES for lead in reversed(LEADS)]
    pos = lead_columns(names)
    assert np.shape(pos) == (12, 8)
    assert [names[i] for i in pos[0]] == [f"I_{f}" for f in LEAD_FEATURES]
    assert [names[row[0]] for row in pos] == [f"{lead}_r_amp" for lead in LEADS]
