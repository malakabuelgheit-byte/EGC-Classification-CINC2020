"""Phase 2 Track B: the five clustering methods on the shared 2,000-record training subsample,
in two spaces (PCA, 10 components; LDA, 5 components). Labels only score the clusters, never form them.

Outputs  results/models/p2/clustering_{comparison,kmeans_k,fcm,dbscan_sweep,som}.csv, clustering_labels.parquet
         results/figures/40_kmeans_elbow_silhouette.png ... 47_clustering_ari_summary.png
Run      python scripts/run_p2_clustering.py        (about 1 minute on 2 CPUs)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clustering import (SOM, FuzzyCMeans, kdistance, knee, load_spaces, score_partition,  # noqa: E402
                            timed)
from src.evaluate import CLASS_ORDER                                                        # noqa: E402
from src.loaders import FIG_DIR, MODELS_DIR                                                 # noqa: E402

OUT = MODELS_DIR / "p2"; OUT.mkdir(parents=True, exist_ok=True); FIG_DIR.mkdir(parents=True, exist_ok=True)
SEED, K = 42, 6
SPACES = ["PCA10", "LDA5"]
CLASS_COL = dict(zip(CLASS_ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
CL_COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7b61c9", "#8a5a2b", "#3fb8c4", "#c43f6a"]
NOISE = "#bdbdbd"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999", "axes.titleweight": "bold"})


def matched_colours(labels, y):
    """Colour each cluster with the class it overlaps most, using a one-to-one Hungarian matching on the
    cluster x class contingency table. Unmatched clusters (k > 6) get extra colours; noise stays grey."""
    from scipy.optimize import linear_sum_assignment
    labels = np.asarray(labels); clusters = [c for c in pd.unique(labels) if c != -1]
    ct = pd.crosstab(labels, y).reindex(index=clusters, columns=CLASS_ORDER, fill_value=0)
    r, c = linear_sum_assignment(-ct.to_numpy())
    col = {ct.index[i]: CLASS_COL[CLASS_ORDER[j]] for i, j in zip(r, c)}
    extra = iter(CL_COL[6:] * 20)
    for cl in ct.loc[[cl for cl in ct.index if cl not in col]].sum(1).sort_values(ascending=False).index:
        col[cl] = next(extra)
    return col


def scatter(ax, E, labels, title, kind="cluster", y=None):
    labels = np.asarray(labels)
    if kind == "class":
        for c in CLASS_ORDER:
            m = labels == c
            ax.scatter(E[m, 0], E[m, 1], s=4, c=CLASS_COL[c], alpha=.65, lw=0, label=c)
    else:
        m = labels == -1
        ax.scatter(E[m, 0], E[m, 1], s=4, c=NOISE, alpha=.5, lw=0)
        col = matched_colours(labels, y)
        for lab, cc in col.items():
            mm = labels == lab
            ax.scatter(E[mm, 0], E[mm, 1], s=4, c=cc, alpha=.65, lw=0)
    ax.set_title(title, fontsize=8.5); ax.set_xticks([]); ax.set_yticks([])


def main():
    S = load_spaces(); y = S["y"]
    emb = pd.read_parquet(MODELS_DIR / "m2" / "embeddings.parquet").set_index("record_id").loc[S["ids"]]
    MAP = emb[["tSNE_p30_1", "tSNE_p30_2"]].to_numpy()          # 2D map from Phase 1 (same 2,000 records)
    rows, labels_all = [], {}

    def add(space, method, setting, labels, secs, extra=None):
        r = {"space": space, "method": method, "setting": setting,
             **score_partition(S[space], labels, y, secs), **(extra or {})}
        rows.append(r); labels_all[f"{space}|{method}|{setting}"] = np.asarray(labels)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

    # ---------------- 1. K-means: k = 2..10, elbow + silhouette
    krows = []
    for sp in SPACES:
        for k in range(2, 11):
            km, s = timed(lambda: KMeans(k, n_init=10, random_state=SEED).fit(S[sp]))
            sc = score_partition(S[sp], km.labels_, y, s)
            krows.append({"space": sp, "k": k, "inertia": km.inertia_, **sc})
    kdf = pd.DataFrame(krows); kdf.to_csv(OUT / "clustering_kmeans_k.csv", index=False)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for i, sp in enumerate(SPACES):
        d = kdf[kdf.space == sp]; col = ["#2a78d6", "#eb6834"][i]
        ax[0].plot(d.k, d.inertia / d.inertia.iloc[0], "o-", c=col, lw=2, ms=4, label=sp)
        ax[1].plot(d.k, d.silhouette, "o-", c=col, lw=2, ms=4, label=sp)
        ax[2].plot(d.k, d.ari, "o-", c=col, lw=2, ms=4, label=sp)
    for a, t in zip(ax, ["Elbow: inertia (relative to k=2)", "Silhouette (higher = better separated)",
                         "ARI vs true class (labels used only here)"]):
        a.axvline(K, color="#888", ls="--", lw=1); a.set(title=t, xlabel="k"); a.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "40_kmeans_elbow_silhouette.png", dpi=150); plt.close(fig)
    for sp in SPACES:
        km, s = timed(lambda: KMeans(K, n_init=10, random_state=SEED).fit(S[sp]))
        best_k = int(kdf[kdf.space == sp].sort_values("silhouette").k.iloc[-1])
        add(sp, "K-means", f"k={K}", km.labels_, s, {"best_silhouette_k": best_k})

    # ---------------- 2. Hierarchical agglomerative: ward / average / complete, cut at k = 6
    for sp in SPACES:
        for link in ["ward", "average", "complete"]:
            hc, s = timed(lambda: AgglomerativeClustering(K, linkage=link).fit(S[sp]))
            add(sp, "Hierarchical", link, hc.labels_, s)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    for a, sp in zip(ax, SPACES):
        Zl = linkage(S[sp], "ward")
        cut = (Zl[-K, 2] + Zl[-K + 1, 2]) / 2                         # height that leaves exactly K clusters
        dendrogram(Zl, ax=a, truncate_mode="lastp", p=30, color_threshold=cut, above_threshold_color="#999",
                   no_labels=True)
        a.axhline(cut, color="#c43f6a", ls="--", lw=1.2); a.text(1, cut * 1.03, f"cut: {K} clusters", color="#c43f6a", fontsize=8)
        a.set(title=f"Ward dendrogram, {sp} (last 30 merges)", ylabel="merge distance")
    fig.tight_layout(); fig.savefig(FIG_DIR / "41_hierarchical_dendrogram.png", dpi=150); plt.close(fig)

    # ---------------- 3. Fuzzy c-means: m = 1.5, 2, 2.5 (and 1.1 as the K-means sanity check)
    frows, fcm_keep = [], {}
    for sp in SPACES:
        km6 = labels_all[f"{sp}|K-means|k={K}"]
        for m in [1.1, 1.5, 2.0, 2.5]:
            f, s = timed(lambda: FuzzyCMeans(K, m=m).fit(S[sp]))
            from sklearn.metrics import adjusted_rand_score
            extra = {"partition_coefficient": f.partition_coefficient_, "partition_entropy": f.partition_entropy_,
                     "iterations": f.n_iter_, "ari_vs_kmeans": adjusted_rand_score(km6, f.labels_)}
            frows.append({"space": sp, "m": m, **extra, **score_partition(S[sp], f.labels_, y, s)})
            fcm_keep[(sp, m)] = f
            if m != 1.1:
                add(sp, "Fuzzy c-means", f"m={m}", f.labels_, s, extra)
    pd.DataFrame(frows).to_csv(OUT / "clustering_fcm.csv", index=False)
    # membership heatmap (LDA5, m = 2): records sorted by hard cluster, then by max membership
    f = fcm_keep[("LDA5", 2.0)]; U = f.u_
    order = np.lexsort((-U.max(1), U.argmax(1)))
    ent = -(U * np.log(U + 1e-12)).sum(1)
    amb = np.argsort(-ent)[:200]                                   # 10% most ambiguous records
    fig = plt.figure(figsize=(12, 3.8)); gs = fig.add_gridspec(1, 3, width_ratios=[2.2, 1, 1])
    a0 = fig.add_subplot(gs[0]); im = a0.imshow(U[order].T, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    a0.set(title="Fuzzy c-means memberships u_ik (LDA5, m=2), records sorted by cluster", xlabel="record", ylabel="cluster")
    fig.colorbar(im, ax=a0, fraction=.03)
    a1 = fig.add_subplot(gs[1])
    for mm, col in zip([1.5, 2.0, 2.5], ["#2a78d6", "#eb6834", "#1baf7a"]):
        a1.hist(fcm_keep[("LDA5", mm)].u_.max(1), bins=30, range=(0, 1), histtype="step", lw=2, color=col, label=f"m={mm}")
    a1.axvline(1 / K, color="#888", ls="--", lw=1); a1.text(1 / K + .01, a1.get_ylim()[1] * .9, "1/k", fontsize=8, color="#666")
    a1.set(title="Highest membership per record", xlabel="max_k u_ik"); a1.legend(frameon=False)
    a2 = fig.add_subplot(gs[2])
    share_all = pd.Series(y).value_counts(normalize=True).reindex(CLASS_ORDER)
    share_amb = pd.Series(y[amb]).value_counts(normalize=True).reindex(CLASS_ORDER).fillna(0)
    xx = np.arange(len(CLASS_ORDER))
    a2.bar(xx - .2, share_all, .38, color="#bbb", label="all 2,000")
    a2.bar(xx + .2, share_amb, .38, color="#2a78d6", label="200 most ambiguous")
    a2.set_xticks(xx, CLASS_ORDER); a2.set(title="Who is ambiguous? (class share)"); a2.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "42_fcm_memberships.png", dpi=150); plt.close(fig)
    pd.DataFrame({"record_id": np.array(S["ids"])[amb], "true_class": y[amb], "entropy": ent[amb],
                  **{f"u{k}": U[amb, k] for k in range(K)}}).to_csv(OUT / "clustering_fcm_ambiguous.csv", index=False)

    # ---------------- 4. SOM: 10 x 10 grid; nodes then grouped into 6 clusters by Ward on the weights
    srows, soms = [], {}
    for sp in SPACES:
        som, s = timed(lambda: SOM(10, 10, n_epochs=20).fit(S[sp]))
        soms[sp] = som
        bmu = som.labels_
        node_cl = AgglomerativeClustering(K, linkage="ward").fit_predict(som.weights_)
        srows.append({"space": sp, "quantization_error": som.quantization_error(S[sp]),
                      "topographic_error": som.topographic_error(S[sp]), "nodes_used": len(set(bmu)), "runtime_s": s})
        add(sp, "SOM", "10x10 nodes", bmu, s, {"quantization_error": srows[-1]["quantization_error"],
                                                "topographic_error": srows[-1]["topographic_error"]})
        add(sp, "SOM", "10x10 -> 6 groups", node_cl[bmu], s)
    pd.DataFrame(srows).to_csv(OUT / "clustering_som.csv", index=False)
    som = soms["LDA5"]; bmu = som.labels_
    hits = np.bincount(bmu, minlength=100).reshape(10, 10)
    maj = pd.Series(y).groupby(bmu).agg(lambda s: s.value_counts().index[0])
    purity = pd.Series(y).groupby(bmu).agg(lambda s: s.value_counts(normalize=True).iloc[0])
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.1))
    im = ax[0].imshow(som.u_matrix(), cmap="Greys"); fig.colorbar(im, ax=ax[0], fraction=.046)
    ax[0].set_title("U-matrix (dark = large distance = border)")
    im = ax[1].imshow(hits, cmap="Blues"); fig.colorbar(im, ax=ax[1], fraction=.046); ax[1].set_title("Hits per node")
    ax[2].set_xlim(-.5, 9.5); ax[2].set_ylim(9.5, -.5); ax[2].set_aspect("equal")
    for node in range(100):
        r, c = divmod(node, 10)
        if node in maj.index:
            ax[2].add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, color=CLASS_COL[maj[node]], alpha=.25 + .75 * purity[node], lw=0))
    ax[2].set_title("Class map: majority class per node (faint = mixed)")
    ax[2].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=CLASS_COL[c], label=c) for c in CLASS_ORDER],
                 frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
    for a in ax: a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Self-organising map, 10 x 10, LDA5 space", fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG_DIR / "43_som_umatrix_classmap.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.5, 3))
    for sp, col in zip(SPACES, ["#2a78d6", "#eb6834"]):
        ax.plot(range(1, 21), soms[sp].qe_history_, "o-", c=col, ms=3, lw=2, label=sp)
    ax.set(title="SOM quantization error per epoch", xlabel="epoch", ylabel="mean distance to BMU"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "43b_som_qe.png", dpi=150); plt.close(fig)

    # ---------------- 5. DBSCAN: eps from the k-distance knee, min_samples 5 / 10 / 20; plus an eps sweep
    drows = []
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for a, sp in zip(ax, SPACES):
        for ms, col in zip([5, 10, 20], ["#2a78d6", "#eb6834", "#1baf7a"]):
            kd = kdistance(S[sp], ms); i = knee(kd); eps = float(kd[i])
            a.plot(kd, c=col, lw=2, label=f"min_samples={ms}: knee eps={eps:.2f}")
            a.plot(i, eps, "o", c=col, ms=6)
            db, s = timed(lambda: DBSCAN(eps=eps, min_samples=ms).fit(S[sp]))
            add(sp, "DBSCAN", f"min_samples={ms}, eps={eps:.2f}", db.labels_, s, {"eps": eps, "min_samples": ms})
            for f_ in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
                db2 = DBSCAN(eps=eps * f_, min_samples=ms).fit(S[sp])
                drows.append({"space": sp, "min_samples": ms, "eps": eps * f_, "eps_factor": f_,
                              **score_partition(S[sp], db2.labels_, y)})
        a.set(title=f"k-distance plot, {sp}", xlabel="points sorted by distance", ylabel="distance to k-th neighbour")
        a.legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG_DIR / "44_dbscan_kdistance.png", dpi=150); plt.close(fig)
    pd.DataFrame(drows).to_csv(OUT / "clustering_dbscan_sweep.csv", index=False)

    # ---------------- comparison table + labels
    comp = pd.DataFrame(rows); comp.to_csv(OUT / "clustering_comparison.csv", index=False)
    lab = pd.DataFrame(labels_all, index=S["ids"]); lab.index.name = "record_id"; lab["true_class"] = y
    lab.to_parquet(OUT / "clustering_labels.parquet")

    # ---------------- 6. before / after on one 2D map (Phase 1 t-SNE of the same 2,000 records)
    show = [("K-means", f"k={K}"), ("Hierarchical", "ward"), ("Hierarchical", "average"), ("Fuzzy c-means", "m=2.0"),
            ("SOM", "10x10 -> 6 groups"), ("DBSCAN", None)]
    for fig_no, sp in zip([45, 46], SPACES):
        fig, ax = plt.subplots(2, 4, figsize=(14, 6.8)); ax = ax.ravel()
        scatter(ax[0], MAP, y, "BEFORE: true class", kind="class")
        ax[0].legend(frameon=False, fontsize=7, markerscale=2.5, loc="lower left")
        for a, (meth, setting) in zip(ax[1:], show):
            sel = comp[(comp.space == sp) & (comp.method == meth)]
            r = sel[sel.setting == setting].iloc[0] if setting else sel.sort_values("ari").iloc[-1]
            scatter(a, MAP, labels_all[f"{sp}|{meth}|{r.setting}"],
                    f"{meth} ({r.setting})\n{int(r.n_clusters)} clusters  ARI={r.ari:.2f}  NMI={r.nmi:.2f}"
                    + (f"  noise={r.noise_frac:.0%}" if meth == "DBSCAN" else ""), y=y)
        ax[-1].axis("off")
        ax[-1].text(0, .5, f"Clusters were formed in the {sp} space;\nthe points are drawn on the Phase 1\nt-SNE map so every panel has the\nsame layout. Each cluster takes the\ncolour of the class it overlaps most\n(one-to-one Hungarian matching), so\nmatching colours = agreement.\nGrey = DBSCAN noise."
                    + ("\n\nLDA uses class labels, so clusters\nin this space are not fully unsupervised." if sp == "LDA5" else ""),
                    fontsize=8.5, va="center")
        fig.suptitle(f"Before and after clustering: {sp} space", fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(FIG_DIR / f"{fig_no}_before_after_{sp}.png", dpi=140); plt.close(fig)

    # ---------------- 7. summary bars
    lbl = comp.method + " (" + comp.setting.str.replace(r", eps=.*", "", regex=True) + ")"
    comp["label"] = lbl
    piv = comp.pivot_table(index="label", columns="space", values="ari", sort=False)
    piv = piv.reindex(piv.max(axis=1).sort_values().index)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    yy = np.arange(len(piv))
    ax.barh(yy - .2, piv["PCA10"], .38, color="#2a78d6", label="PCA, 10 components (unsupervised)")
    ax.barh(yy + .2, piv["LDA5"], .38, color="#eb6834", label="LDA, 5 components (uses labels)")
    ax.set_yticks(yy, piv.index, fontsize=8); ax.axvline(0, color="#666", lw=.8)
    ax.set(title="Agreement with the true diagnoses (ARI)", xlabel="adjusted Rand index (0 = chance, 1 = perfect)")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "47_clustering_ari_summary.png", dpi=150); plt.close(fig)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
