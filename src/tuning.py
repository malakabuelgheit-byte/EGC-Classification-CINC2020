"""Metaheuristic hyperparameter tuning of the LVQ and RBF networks (Phase 2, Track C).

The chain is: a searcher proposes three numbers in [0, 1] -> `decode` turns them into model settings ->
`evaluate_setting` scores them on 3 folds -> `fitness` penalises overfitting -> every evaluation is logged.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .evaluate import cv_evaluate
from .lvq import LVQClassifier
from .models import ColumnSelector
from .reduction import ClipZ

SEED = 42                # every model uses this, so a setting always gets the same score
CLIP = 5.0               # standardised features are clipped to +-CLIP standard deviations
GAP_ALLOWED = 0.05       # train - CV macro-F1 above this is penalised ...
PENALTY_WEIGHT = 0.5     # ... by this much per unit

# setting name -> (low, high, scale), in the order of the three searched numbers
SPACES = {
    "lvq": {"n_prototypes": (1, 20, "int"), "learning_rate": (0.005, 0.3, "log"), "epochs": (5, 40, "int")},
    "rbf": {"n_centers": (20, 400, "int"), "width": (0.1, 10, "log"), "ridge": (1e-4, 10, "log")},
}
# untuned settings; "rbf" is filled with Track A's defaults when src/rbf.py arrives
DEFAULTS = {"lvq": {"n_prototypes": 5, "learning_rate": 0.05, "epochs": 20}, "rbf": {}}


# ------------------------------------------------------------------ search space, pipeline, fitness
def decode(model: str, u: np.ndarray) -> dict:
    """Map a point in [0, 1]^3 to model settings. Points outside the cube are clipped onto it."""
    params = {}
    for (name, (lo, hi, scale)), v in zip(SPACES[model].items(), np.clip(u, 0, 1)):
        if scale == "int":
            params[name] = int(round(lo + float(v) * (hi - lo)))
        else:
            params[name] = float(lo * (hi / lo) ** float(v))
    return params


def make_classifier(model: str, params: dict):
    if model == "lvq":
        return LVQClassifier(random_state=SEED, **params)
    if model == "rbf":
        try:
            from .rbf import RBFClassifier
        except ImportError as e:
            raise ImportError("The RBF network (src/rbf.py) is Track A's file and is not available yet.") from e
        return RBFClassifier(random_state=SEED, **params)
    raise ValueError(f"unknown model: {model!r}")


def build_pipeline(model: str, params: dict, columns=None, reducer=None, clip: bool = True) -> Pipeline:
    """[ColumnSelector] -> median imputer -> StandardScaler -> [ClipZ] -> [reducer] -> classifier."""
    steps = [("select", ColumnSelector(columns))] if columns is not None else []
    steps += [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    if clip:
        steps.append(("clip", ClipZ(CLIP)))
    if reducer is not None:
        steps.append(("reduce", reducer))
    return Pipeline(steps + [("clf", make_classifier(model, params))])


def fitness(train_f1: float, cv_f1: float, penalty: bool = True) -> float:
    if not penalty:
        return cv_f1
    return cv_f1 - PENALTY_WEIGHT * max(0.0, (train_f1 - cv_f1) - GAP_ALLOWED)


def evaluate_setting(model: str, params: dict, fold_data) -> tuple[float, float]:
    """(train macro-F1, validation macro-F1), each averaged over the folds.
    `fold_data` is [(Xa, ya, Xb, yb)], already imputed and standardised (selection.make_inner_task)."""
    train, val = [], []
    for Xa, ya, Xb, yb in fold_data:
        Xa, Xb = np.clip(Xa, -CLIP, CLIP), np.clip(Xb, -CLIP, CLIP)
        m = make_classifier(model, params).fit(Xa, ya)
        train.append(f1_score(ya, m.predict(Xa), average="macro"))
        val.append(f1_score(yb, m.predict(Xb), average="macro"))
    return float(np.mean(train)), float(np.mean(val))


def setting_curves(model: str, grid: dict, X, y, folds, columns, n_jobs: int = 10) -> pd.DataFrame:
    """Train and 5-fold CV macro-F1 while one setting varies over `grid[name]` and the others stay default.
    The columns match evaluate.validation_curve_figure."""
    points = [(name, value) for name, values in grid.items() for value in values]

    def score(name, value):
        pipe = build_pipeline(model, {**DEFAULTS[model], name: value}, columns)
        row = cv_evaluate(pipe, X, y, folds, f"{model}_{name}_{value}")["row"]
        return {"param": name, "value": value,
                "train_mean": row["f1_macro_train_mean"], "train_std": row["f1_macro_train_std"],
                "val_mean": row["f1_macro_val_mean"], "val_std": row["f1_macro_val_std"]}

    return pd.DataFrame(Parallel(n_jobs=n_jobs)(delayed(score)(*p) for p in points))


# ------------------------------------------------------------------ searchers
# Each one maximises f over [0, 1]^dim with exactly n * rounds calls and returns (best point, best score).
# The first call on the generator is rng.random((n, dim)), so for one seed all four start from the same
# n candidates. The searchers' own settings are fixed here and never tuned.
def _evaluate(f, X: np.ndarray, best: tuple) -> tuple[np.ndarray, tuple]:
    """Score every row of X; return the scores and the best (point, score) seen so far."""
    scores = np.array([f(x.copy()) for x in X], float)
    i = int(scores.argmax())
    if scores[i] > best[1]:
        best = (X[i].copy(), float(scores[i]))
    return scores, best


def _start(f, dim: int, n: int, seed: int):
    rng = np.random.default_rng(seed)
    X = rng.random((n, dim))
    scores, best = _evaluate(f, X, (None, -np.inf))
    return rng, X, scores, best


def random_search(f, dim: int = 3, n: int = 20, rounds: int = 15, seed: int = 0):
    """The control: n new uniform points every round."""
    rng, _, _, best = _start(f, dim, n, seed)
    for _ in range(rounds - 1):
        _, best = _evaluate(f, rng.random((n, dim)), best)
    return best


def ga(f, dim: int = 3, n: int = 20, rounds: int = 15, seed: int = 0):
    """Tournament of 3, blend crossover (p = 0.9), N(0, 0.1) mutation (p = 0.2 per gene), 1 elite."""
    rng, X, scores, best = _start(f, dim, n, seed)

    def parent():
        three = rng.integers(n, size=3)
        return X[three[scores[three].argmax()]]

    for _ in range(rounds - 1):
        children = np.empty((n, dim))
        for i in range(n):
            p1, p2 = parent(), parent()
            if rng.random() < 0.9:
                m = rng.random(dim)
                child = m * p1 + (1 - m) * p2
            else:
                child = p1.copy()
            child += (rng.random(dim) < 0.2) * rng.normal(0, 0.1, dim)
            children[i] = np.clip(child, 0, 1)
        new_scores, best = _evaluate(f, children, best)
        elite, worst = scores.argmax(), new_scores.argmin()     # the elite keeps its known score
        children[worst], new_scores[worst] = X[elite], scores[elite]
        X, scores = children, new_scores
    return best


def pso(f, dim: int = 3, n: int = 20, rounds: int = 15, seed: int = 0):
    """Inertia 0.9 -> 0.4, c1 = c2 = 1.5, speed limited to 0.2."""
    rng, X, scores, best = _start(f, dim, n, seed)
    V = np.zeros_like(X)
    own, own_scores = X.copy(), scores.copy()
    for w in np.linspace(0.9, 0.4, rounds - 1):
        R1, R2 = rng.random((n, dim)), rng.random((n, dim))
        V = np.clip(w * V + 1.5 * R1 * (own - X) + 1.5 * R2 * (best[0] - X), -0.2, 0.2)
        X = np.clip(X + V, 0, 1)
        scores, best = _evaluate(f, X, best)
        better = scores > own_scores
        own[better], own_scores[better] = X[better], scores[better]
    return best


def gwo(f, dim: int = 3, n: int = 20, rounds: int = 15, seed: int = 0):
    """Grey wolves move to the mean of three points suggested by the three best points seen so far;
    the exploration factor a falls from 2 toward 0."""
    rng, X, scores, best = _start(f, dim, n, seed)
    top = np.argsort(-scores, kind="stable")[:3]
    leaders, leader_scores = X[top].copy(), scores[top].copy()
    for r in range(1, rounds):
        a = 2 * (1 - r / rounds)
        P = []
        for L in leaders:
            A = a * (2 * rng.random((n, dim)) - 1)
            C = 2 * rng.random((n, dim))
            P.append(L - A * np.abs(C * L - X))
        X = np.clip(np.mean(P, axis=0), 0, 1)
        scores, best = _evaluate(f, X, best)
        pool, pool_scores = np.vstack([leaders, X]), np.concatenate([leader_scores, scores])
        top = np.argsort(-pool_scores, kind="stable")[:3]
        leaders, leader_scores = pool[top], pool_scores[top]
    return best


SEARCHERS = {"random": random_search, "ga": ga, "pso": pso, "gwo": gwo}


# ------------------------------------------------------------------ runner
def run_search(model: str, searcher: str, seed: int, fold_data, penalty: bool = True,
               n: int = 20, rounds: int = 15) -> pd.DataFrame:
    """One search; one row per evaluation."""
    rows = []

    def objective(u):
        params = decode(model, u)
        train_f1, cv_f1 = evaluate_setting(model, params, fold_data)
        score = fitness(train_f1, cv_f1, penalty)
        rows.append({"model": model, "searcher": searcher, "penalty": penalty, "seed": seed,
                     "eval": len(rows) + 1, "round": len(rows) // n + 1, "params": json.dumps(params),
                     "train_f1": train_f1, "cv_f1": cv_f1, "gap": train_f1 - cv_f1, "fitness": score})
        return score

    SEARCHERS[searcher](objective, dim=len(SPACES[model]), n=n, rounds=rounds, seed=seed)
    return pd.DataFrame(rows)


def _run_job(job, fold_data, path: Path, n: int, rounds: int) -> None:
    model, searcher, seed, penalty = job
    tmp = path.with_suffix(".tmp")            # renamed when complete, so a half-written file is never read
    run_search(model, searcher, seed, fold_data, penalty, n, rounds).to_csv(tmp, index=False)
    tmp.replace(path)


def run_many(jobs, fold_data, out_dir, n_jobs: int = 10, n: int = 20, rounds: int = 15) -> pd.DataFrame:
    """Run `jobs` = [(model, searcher, seed, penalty)] in parallel, one CSV each in `out_dir`.
    A job whose CSV already holds n * rounds evaluations is not run again."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{m}_{s}_s{seed}_p{int(pen)}.csv" for m, s, seed, pen in jobs]
    todo = [(j, p) for j, p in zip(jobs, paths) if not p.exists() or len(pd.read_csv(p)) != n * rounds]
    Parallel(n_jobs=n_jobs)(delayed(_run_job)(j, fold_data, p, n, rounds) for j, p in todo)
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


# ------------------------------------------------------------------ winners and statistics
def score_winners(runs: pd.DataFrame, X, y, folds, columns, n_jobs: int = 10,
                  dummy_f1: float | None = None) -> pd.DataFrame:
    """The best-fitness setting of every run, scored by `cv_evaluate` on the shared 5 folds."""
    runs = runs.reset_index(drop=True)
    best = runs.loc[runs.groupby(["model", "searcher", "penalty", "seed"], sort=False)["fitness"].idxmax()]

    def score(r):
        pipe = build_pipeline(r.model, json.loads(r.params), columns)
        name = f"{r.model}_{r.searcher}_s{r.seed}_p{int(r.penalty)}"
        return cv_evaluate(pipe, X, y, folds, name, dummy_f1=dummy_f1)["row"]

    cv = Parallel(n_jobs=n_jobs)(delayed(score)(r) for r in best.itertuples(index=False))
    keep = ["model", "searcher", "penalty", "seed", "params", "train_f1", "cv_f1", "gap", "fitness"]
    return pd.concat([best[keep].reset_index(drop=True), pd.DataFrame(cv)], axis=1)


def holm(p) -> np.ndarray:
    """Holm step-down correction of a family of p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    stepped = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(stepped, 1.0)
    return out


def compare_searchers(df: pd.DataFrame, value: str) -> tuple[float, pd.DataFrame]:
    """Friedman p-value over the searchers (paired by seed), then Wilcoxon signed-rank pairs with Holm
    correction. `df` holds one row per (searcher, seed): filter it to one model and penalty first."""
    table = df.pivot(index="seed", columns="searcher", values=value)
    names = [s for s in SEARCHERS if s in table.columns]
    table = table[names]
    if (table.nunique(axis=1) == 1).all():
        p_all = 1.0
    elif len(names) < 3:                        # Friedman is defined for 3 or more groups
        p_all = np.nan
    else:
        p_all = float(friedmanchisquare(*(table[s] for s in names)).pvalue)
    rows = []
    for a, b in combinations(names, 2):
        d = (table[a] - table[b]).to_numpy()
        p = 1.0 if np.all(d == 0) else float(wilcoxon(d).pvalue)
        rows.append({"a": a, "b": b, "median_diff": float(np.median(d)), "p": p})
    pairs = pd.DataFrame(rows)
    pairs["p_holm"] = holm(pairs["p"])
    return p_all, pairs


def save_results(runs: pd.DataFrame, winners: pd.DataFrame, out_dir) -> dict:
    """Write tuning_evals.parquet, tuning_winners.csv, tuning_stats.csv and tuned_settings.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_parquet(out_dir / "tuning_evals.parquet", index=False)
    winners.to_csv(out_dir / "tuning_winners.csv", index=False)

    stats, settings = [], {}
    for model, w in winners[winners["penalty"]].groupby("model", sort=False):
        for value in ("fitness", "f1_macro_val_mean"):
            p, pairs = compare_searchers(w, value)
            stats.append(pd.DataFrame([{"model": model, "value": value, "test": "friedman", "p": p}]))
            stats.append(pairs.assign(model=model, value=value, test="wilcoxon"))
        settings[model] = {"default": DEFAULTS[model]}
        for s in SEARCHERS:                     # best 5-fold macro-F1 across seeds
            r = w[w["searcher"] == s]
            if len(r):
                settings[model][s] = json.loads(r.loc[r["f1_macro_val_mean"].idxmax(), "params"])

    columns = ["model", "value", "test", "a", "b", "median_diff", "p", "p_holm"]
    pd.concat(stats, ignore_index=True)[columns].to_csv(out_dir / "tuning_stats.csv", index=False)
    (out_dir / "tuned_settings.json").write_text(json.dumps(settings, indent=2))
    return settings


# ------------------------------------------------------------------ figures
def _panels(models):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, len(models), figsize=(6 * len(models), 4.2), squeeze=False)
    return fig, ax[0]


def convergence_figure(runs: pd.DataFrame):
    """Best fitness so far against evaluations: median over seeds, shaded between the quartiles."""
    runs = runs[runs["penalty"]]
    models = list(runs["model"].unique())
    fig, axes = _panels(models)
    for ax, model in zip(axes, models):
        for s in SEARCHERS:
            r = runs[(runs["model"] == model) & (runs["searcher"] == s)]
            if r.empty:
                continue
            best = r.pivot(index="eval", columns="seed", values="fitness").cummax()
            line, = ax.plot(best.index, best.median(axis=1), label=s)
            ax.fill_between(best.index, best.quantile(0.25, axis=1), best.quantile(0.75, axis=1),
                            color=line.get_color(), alpha=0.15)
        ax.set(title=model.upper(), xlabel="Evaluations", ylabel="Best fitness so far")
        ax.legend()
    fig.tight_layout()
    return fig


def seed_boxplot(winners: pd.DataFrame, value: str):
    """`value` of each run's winner, one box per searcher (penalty on)."""
    winners = winners[winners["penalty"]]
    models = list(winners["model"].unique())
    fig, axes = _panels(models)
    for ax, model in zip(axes, models):
        w = winners[winners["model"] == model]
        names = [s for s in SEARCHERS if s in set(w["searcher"])]
        ax.boxplot([w.loc[w["searcher"] == s, value] for s in names], tick_labels=names)
        ax.set(title=model.upper(), ylabel=value)
    fig.tight_layout()
    return fig


def ablation_figure(winners: pd.DataFrame):
    """PSO with and without the gap penalty: 5-fold macro-F1 and train - CV gap of the winners."""
    w = winners[winners["searcher"] == "pso"]
    models = list(w["model"].unique())
    fig, axes = _panels(["f1", "gap"])
    for ax, value, title in zip(axes, ["f1_macro_val_mean", "gap_f1_macro"],
                                ["5-fold CV macro-F1", "Train - CV gap"]):
        boxes, labels = [], []
        for model in models:
            for penalty, tag in ((True, "with penalty"), (False, "without")):
                boxes.append(w.loc[(w["model"] == model) & (w["penalty"] == penalty), value])
                labels.append(f"{model.upper()}\n{tag}")
        ax.boxplot(boxes, tick_labels=labels)
        ax.set(title=title)
    fig.tight_layout()
    return fig
