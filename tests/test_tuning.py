"""Tuning code tests on synthetic data (no dataset needed)."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.selection import make_inner_task
from src.tuning import (DEFAULTS, SEARCHERS, SPACES, ablation_figure, build_pipeline, compare_searchers, convergence_figure,
                        decode, evaluate_setting, fitness, holm, make_classifier, run_many, run_search,
                        save_results, score_winners, seed_boxplot,
                        setting_curves)


@pytest.fixture()
def toy():
    """3 separable classes, 60 records each. Column "a" and "b" carry the signal; "a" has one missing value."""
    rng = np.random.default_rng(0)
    centres = np.array([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]])
    Z = np.vstack([c + rng.normal(size=(60, 2)) for c in centres])
    ids = [f"r{i}" for i in range(180)]
    X = pd.DataFrame(Z, index=ids, columns=["a", "b"])
    X["noise"] = rng.normal(size=180)
    X.iloc[0, 0] = np.nan
    y = pd.Series(np.repeat(["NSR", "AF", "SB"], 60), index=ids)
    return X, y


@pytest.fixture()
def fold_data(toy):
    X, y = toy
    return make_inner_task(X, y, 3).fold_data


# ------------------------------------------------------------------ search space, pipeline, fitness
def test_decode_hits_both_ends():
    lo, hi = decode("lvq", np.zeros(3)), decode("lvq", np.ones(3))
    assert lo == {"n_prototypes": 1, "learning_rate": pytest.approx(0.005), "epochs": 5}
    assert hi == {"n_prototypes": 20, "learning_rate": pytest.approx(0.3), "epochs": 40}
    assert isinstance(lo["epochs"], int)
    assert decode("lvq", np.full(3, -1.0)) == lo and decode("lvq", np.full(3, 2.0)) == hi


def test_log_scale_midpoint():
    assert decode("rbf", np.full(3, 0.5))["width"] == pytest.approx(1.0)


def test_fitness_penalises_only_large_gaps():
    assert fitness(0.80, 0.70) == pytest.approx(0.675)
    assert fitness(0.74, 0.70) == pytest.approx(0.70)
    assert fitness(0.80, 0.70, penalty=False) == pytest.approx(0.70)


def test_missing_rbf_has_a_clear_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "src.rbf", None)      # makes the import fail
    with pytest.raises(ImportError, match="Track A"):
        make_classifier("rbf", {})
    make_classifier("lvq", {})


def test_pipeline_selects_imputes_and_clips(toy):
    X, y = toy
    pipe = build_pipeline("lvq", {"n_prototypes": 1}, columns=["a", "b"]).fit(X, y)
    assert pipe.named_steps["clf"].prototypes_.shape == (3, 2)
    far = pd.DataFrame([[1e6, -1e6, 0.0]], columns=X.columns)
    assert np.abs(pipe[:-1].transform(far)).max() == 5
    assert "clip" not in build_pipeline("lvq", {}, clip=False).named_steps


def test_evaluate_setting_scores_train_and_cv(fold_data):
    train_f1, cv_f1 = evaluate_setting("lvq", {"n_prototypes": 1, "epochs": 5}, fold_data)
    assert 0.9 < cv_f1 <= 1 and 0.9 < train_f1 <= 1


# ------------------------------------------------------------------ searchers
TARGET = np.array([0.3, 0.7, 0.6])


def record(name, seed=0):
    seen = []

    def f(u):
        seen.append(u.copy())
        return -((u - TARGET) ** 2).sum()

    best_u, best = SEARCHERS[name](f, seed=seed)
    return np.array(seen), best_u, best


@pytest.mark.parametrize("name", SEARCHERS)
def test_budget_bounds_and_best(name):
    seen, best_u, best = record(name)
    assert seen.shape == (300, 3)
    assert seen.min() >= 0 and seen.max() <= 1
    assert best == pytest.approx(max(-((u - TARGET) ** 2).sum() for u in seen))
    assert -((best_u - TARGET) ** 2).sum() == pytest.approx(best)
    np.testing.assert_array_equal(seen, record(name)[0])       # repeatable


def test_all_start_from_the_same_candidates():
    first = [record(n)[0][:20] for n in SEARCHERS]
    assert all((x == first[0]).all() for x in first)


@pytest.mark.parametrize("name", ["ga", "pso", "gwo"])
def test_beats_random_on_an_easy_problem(name):
    mine = np.median([record(name, s)[2] for s in range(10)])
    rand = np.median([record("random", s)[2] for s in range(10)])
    assert mine > rand


# ------------------------------------------------------------------ runner, winners, statistics, figures
def test_holm_known_example():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def seeds_table(shift):                       # 4 searchers x 10 seeds
    base = np.linspace(0.70, 0.72, 10)
    return pd.DataFrame([{"searcher": s, "seed": i, "fitness": base[i] + shift.get(s, 0) * (1 + i / 10)}
                         for s in SEARCHERS for i in range(10)])


def test_compare_finds_a_real_difference():
    p, pairs = compare_searchers(seeds_table({"random": -0.05}), "fitness")
    assert p < 0.05 and len(pairs) == 6
    vs_random = pairs[(pairs.a == "random") | (pairs.b == "random")]
    assert (vs_random.p_holm < 0.05).all()


def test_identical_scores_do_not_crash():
    p, pairs = compare_searchers(seeds_table({}), "fitness")
    assert p == 1 and (pairs.p_holm == 1).all()


def test_run_search_logs_every_evaluation(fold_data):
    runs = run_search("lvq", "random", 3, fold_data, n=4, rounds=2)
    assert list(runs.columns) == ["model", "searcher", "penalty", "seed", "eval", "round", "params",
                                  "train_f1", "cv_f1", "gap", "fitness"]
    assert runs["eval"].tolist() == list(range(1, 9))
    assert runs["round"].tolist() == [1] * 4 + [2] * 4
    assert set(json.loads(runs.params[0])) == set(SPACES["lvq"])
    np.testing.assert_allclose(runs.gap, runs.train_f1 - runs.cv_f1)
    np.testing.assert_allclose(runs.fitness, [fitness(t, c) for t, c in zip(runs.train_f1, runs.cv_f1)])


def test_run_many_resumes(fold_data, tmp_path):
    jobs = [("lvq", "random", 0, True), ("lvq", "pso", 0, True)]
    first = run_many(jobs, fold_data, tmp_path, n_jobs=1, n=4, rounds=2)
    assert len(first) == 16
    files = sorted(tmp_path.glob("*.csv"))
    kept = files[0].stat().st_mtime_ns
    files[1].unlink()                         # pretend this run never finished
    again = run_many(jobs, fold_data, tmp_path, n_jobs=1, n=4, rounds=2)
    assert files[0].stat().st_mtime_ns == kept
    pd.testing.assert_frame_equal(first, again)


def test_run_many_redoes_a_run_with_another_budget(fold_data, tmp_path):
    jobs = [("lvq", "random", 0, True)]
    run_many(jobs, fold_data, tmp_path, n_jobs=1, n=4, rounds=1)
    assert len(run_many(jobs, fold_data, tmp_path, n_jobs=1, n=4, rounds=2)) == 8


def fake_runs():
    """2 searchers x 2 seeds x 2 penalty settings, 3 evaluations each."""
    rows = []
    for searcher in ("random", "pso"):
        for seed in (0, 1):
            for penalty in (True, False):
                for i, fit in enumerate([0.5, 0.9, 0.7], 1):
                    params = {"n_prototypes": i, "learning_rate": 0.05, "epochs": 5}
                    rows.append({"model": "lvq", "searcher": searcher, "penalty": penalty, "seed": seed,
                                 "eval": i, "round": 1, "params": json.dumps(params), "train_f1": fit + 0.1,
                                 "cv_f1": fit, "gap": 0.1, "fitness": fit})
    return pd.DataFrame(rows)


def test_score_winners_takes_the_best_setting_of_each_run(toy):
    X, y = toy
    folds = make_inner_task(X, y, 5).folds
    winners = score_winners(fake_runs(), X, y, folds, ["a", "b"], n_jobs=1)
    assert len(winners) == 8
    assert (winners.fitness == 0.9).all()
    assert winners.params.map(lambda p: json.loads(p)["n_prototypes"]).eq(2).all()
    assert (winners.f1_macro_val_mean > 0.9).all() and "gap_f1_macro" in winners


def test_figures_draw_one_panel_per_model():
    runs = fake_runs()
    winners = runs[runs["eval"] == 2].assign(f1_macro_val_mean=0.7, gap_f1_macro=0.05)
    conv = convergence_figure(runs)
    assert len(conv.axes) == 1 and len(conv.axes[0].lines) == 2       # one curve per searcher
    assert len(seed_boxplot(winners, "fitness").axes) == 1
    assert len(ablation_figure(winners).axes) == 2                    # CV F1 and gap
    plt.close("all")


def test_save_results_writes_the_four_files(tmp_path):
    runs = fake_runs()
    winners = runs[runs["eval"] == 2].copy()
    winners["f1_macro_val_mean"] = [0.7 + 0.01 * i for i in range(len(winners))]
    winners.loc[(winners.searcher == "pso") & (winners.seed == 1) & winners.penalty, "params"] = json.dumps(
        {"n_prototypes": 9})
    winners.loc[(winners.searcher == "pso") & (winners.seed == 1) & winners.penalty, "f1_macro_val_mean"] = 0.99
    winners.loc[~winners.penalty, "f1_macro_val_mean"] = 1.0        # the ablation must not be picked

    save_results(runs, winners, tmp_path)

    assert len(pd.read_parquet(tmp_path / "tuning_evals.parquet")) == len(runs)
    assert len(pd.read_csv(tmp_path / "tuning_winners.csv")) == len(winners)
    stats = pd.read_csv(tmp_path / "tuning_stats.csv")
    assert set(stats["value"]) == {"fitness", "f1_macro_val_mean"}
    assert set(stats["test"]) == {"friedman", "wilcoxon"}
    settings = json.loads((tmp_path / "tuned_settings.json").read_text())
    assert settings["lvq"]["default"] == DEFAULTS["lvq"]
    assert settings["lvq"]["pso"] == {"n_prototypes": 9}
    assert set(settings["lvq"]) == {"default", "random", "pso"}


def test_setting_curves_varies_one_setting_at_a_time(toy):
    X, y = toy
    folds = make_inner_task(X, y, 5).folds
    df = setting_curves("lvq", {"n_prototypes": [1, 3], "epochs": [2]}, X, y, folds, ["a", "b"], n_jobs=1)
    assert df[["param", "value"]].values.tolist() == [["n_prototypes", 1], ["n_prototypes", 3], ["epochs", 2]]
    assert list(df.columns) == ["param", "value", "train_mean", "train_std", "val_mean", "val_std"]
    assert (df["val_mean"] > 0.9).all()
