"""Phase 2 Track B: ANFIS on the 5 LDA components, 5-fold CV on the shared folds (training 80% only).

Main model: 2 Gaussian MFs per input -> 32 rules. Comparison: 3 MFs -> 243 rules (rule explosion / overfitting).
The test set is NOT touched here (Track A scores the final model once with fit_and_test).

Outputs  results/models/p2/anfis_cv.csv, anfis_oof_mf2.parquet, anfis_rules.csv, anfis_mfs.csv,
         anfis_lda_top_features.csv, anfis_history.csv
         results/figures/48_anfis_training_mfs.png, 49_anfis_rules.png, 49b_anfis_confusion_cv.png
Run      python scripts/run_p2_anfis.py        (about 2-3 minutes on 2 CPUs)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.anfis import make_anfis_pipeline                                                     # noqa: E402
from src.evaluate import (CLASS_ORDER, append_result, confusion, confusion_figure, cv_evaluate,  # noqa: E402
                          load_task, summary_columns, train_part)
from src.loaders import FIG_DIR, MODELS_DIR                                                    # noqa: E402

torch.set_num_threads(2)
OUT = MODELS_DIR / "p2"; OUT.mkdir(parents=True, exist_ok=True)
CSV = OUT / "anfis_cv.csv"
DUMMY_F1 = 0.166
LD = ["LD1", "LD2", "LD3", "LD4", "LD5"]
CLASS_COL = dict(zip(CLASS_ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999", "axes.titleweight": "bold"})


def main():
    X, y, splits = load_task()
    Xtr, ytr = train_part(X, y, splits)
    folds = splits["folds"]
    if CSV.exists():
        CSV.unlink()

    res = {}
    for n_mfs in (2, 3):
        name = f"ANFIS|LDA5|mf={n_mfs}"
        r = cv_evaluate(make_anfis_pipeline(n_mfs=n_mfs), Xtr, ytr, folds, name, n_jobs=1, dummy_f1=DUMMY_F1)
        row = {"model": "ANFIS", "n_mfs": n_mfs, "n_rules": n_mfs ** 5, **r["row"]}
        append_result(row, CSV); res[n_mfs] = r
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary_columns(r["row"]).items()}, flush=True)
    res[2]["oof"].to_parquet(OUT / "anfis_oof_mf2.parquet")

    # confusion matrix from the pooled out-of-fold predictions (CV, not test)
    oof = res[2]["oof"]
    raw, norm = confusion(oof.y_true, oof.y_pred, CLASS_ORDER)
    fig = confusion_figure(raw, norm, "ANFIS (32 rules, LDA5): 5-fold out-of-fold confusion matrix")
    fig.savefig(FIG_DIR / "49b_anfis_confusion_cv.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # final ANFIS on the whole training 80% for interpretation (rules, MFs, training curve)
    pipe = make_anfis_pipeline(n_mfs=2, verbose=True).fit(Xtr, ytr)
    anfis, front = pipe[-1], pipe[:-1]
    Ztr = front.transform(Xtr)
    rules = pd.DataFrame(anfis.rule_table(Ztr, LD)); rules.to_csv(OUT / "anfis_rules.csv", index=False)
    mfs = pd.DataFrame(anfis.membership_functions(LD)); mfs.to_csv(OUT / "anfis_mfs.csv", index=False)
    hist = pd.DataFrame(anfis.history_, columns=["epoch", "train_loss", "val_loss"]); hist.to_csv(OUT / "anfis_history.csv", index=False)
    lda = pipe.named_steps["lda"]
    sc = pd.DataFrame(lda.scalings_[:, :5], index=X.columns, columns=LD)
    top = []
    for c in LD:
        s = sc[c].reindex(sc[c].abs().sort_values(ascending=False).index[:5])
        top.append({"component": c, "explained_ratio": float(lda.explained_variance_ratio_[LD.index(c)]),
                    "top_features": ", ".join(f"{f} ({v:+.2f})" for f, v in s.items())})
    pd.DataFrame(top).to_csv(OUT / "anfis_lda_top_features.csv", index=False)
    print(pd.DataFrame(top).to_string(), flush=True)
    print(rules.head(8).to_string(), flush=True)

    # figure 48: training curve + learned membership functions
    fig, ax = plt.subplots(1, 6, figsize=(16, 3.1), gridspec_kw={"width_ratios": [1.4, 1, 1, 1, 1, 1]})
    ax[0].plot(hist.epoch, hist.train_loss, c="#2a78d6", lw=2, label="train")
    ax[0].plot(hist.epoch, hist.val_loss, c="#eb6834", lw=2, label="validation (15% of train)")
    ax[0].axvline(anfis.best_epoch_, color="#888", ls="--", lw=1)
    ax[0].text(anfis.best_epoch_ + 1, ax[0].get_ylim()[1] * .95, f"best epoch {anfis.best_epoch_}", fontsize=8, color="#666", va="top")
    ax[0].set(title="Training (early stopping)", xlabel="epoch", ylabel="weighted cross-entropy"); ax[0].legend(frameon=False, fontsize=7.5)
    for i, (a, c) in enumerate(zip(ax[1:], LD)):
        z = Ztr[:, i]; xs = np.linspace(np.percentile(z, .5), np.percentile(z, 99.5), 300)
        a.hist(z, bins=40, density=True, color="#ddd")
        a2 = a.twinx(); a2.set_ylim(0, 1.05); a2.set_yticks([0, 1]) if i == 4 else a2.set_yticks([])
        for (_, mf), col in zip(mfs[mfs.input == c].iterrows(), ["#2a78d6", "#eb6834"]):
            a2.plot(xs, np.exp(-0.5 * ((xs - mf.centre) / mf.width) ** 2), c=col, lw=2, label=mf.mf)
        a.set_yticks([]); a.set_title(f"{c} membership functions", fontsize=8.5)
        if i == 0: a2.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG_DIR / "48_anfis_training_mfs.png", dpi=150); plt.close(fig)

    # figure 49: rules - coverage and the class each rule votes for
    top_r = rules.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.barh(range(len(top_r)), top_r.coverage * 100, color=[CLASS_COL[c] for c in top_r.then_class], height=.7)
    for i, (_, r) in enumerate(top_r.iterrows()):
        ax.text(r.coverage * 100 + .3, i, f"THEN {r.then_class} (p={r.then_prob:.2f})", va="center", fontsize=8)
    ax.set_yticks(range(len(top_r)), [f"R{r.rule}: " + r["if"].replace(" AND ", ", ").replace(" is ", "=") for _, r in top_r.iterrows()], fontsize=7.5)
    ax.set(title="ANFIS: the 12 rules that cover most records (mean normalised firing strength)", xlabel="coverage, % of training records")
    ax.set_xlim(0, top_r.coverage.max() * 100 * 1.35)
    fig.tight_layout(); fig.savefig(FIG_DIR / "49_anfis_rules.png", dpi=150); plt.close(fig)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
