"""Build report/sections/P2_B_sections.docx (Track B: clustering + ANFIS) from the saved results, so every number
in the text comes from results/models/p2/*. Section numbers are left out; Track A numbers them when merging.
Run:  python scripts/report_p2_b.py
"""
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
P2, F = ROOT / "results/models/p2", ROOT / "results/figures"
c = pd.read_csv(P2 / "clustering_comparison.csv"); fcm = pd.read_csv(P2 / "clustering_fcm.csv")
som = pd.read_csv(P2 / "clustering_som.csv").set_index("space"); kk = pd.read_csv(P2 / "clustering_kmeans_k.csv")
dbs = pd.read_csv(P2 / "clustering_dbscan_sweep.csv"); a = pd.read_csv(P2 / "anfis_cv.csv").set_index("n_mfs")
rules = pd.read_csv(P2 / "anfis_rules.csv"); top = pd.read_csv(P2 / "anfis_lda_top_features.csv")
ref = pd.read_csv(ROOT / "results/models/table_cv_test_sets_abc.csv", index_col=0)
amb = pd.read_csv(P2 / "clustering_fcm_ambiguous.csv").true_class.value_counts(normalize=True)
oof = pd.read_parquet(P2 / "anfis_oof_mf2.parquet"); cm = pd.crosstab(oof.y_true, oof.y_pred)


def get(space, method, setting):
    return c[(c.space == space) & (c.method == method) & (c.setting.str.startswith(setting))].iloc[0]


d = Document(ROOT / "report/sections/M1_sections.docx")
for el in list(d.element.body):
    if el.tag != qn("w:sectPr"):
        d.element.body.remove(el)
H = lambda t, l=1: d.add_heading(t, l)
P = lambda t: d.add_paragraph(t)


def B(t, lead=None):
    p = d.add_paragraph(style="List Bullet")
    if lead:
        p.add_run(lead).bold = True
    p.add_run(t)


def fig(name, cap, w=6.2):
    d.add_picture(str(F / name), width=Inches(w)); d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = d.add_paragraph(cap).runs[0]; r.italic = True; r.font.size = Pt(9)


def table(df, cap, widths, size=8.5):
    r = d.add_paragraph(cap).runs[0]; r.bold = True; r.font.size = Pt(9)
    t = d.add_table(rows=1, cols=len(df.columns)); t.style = "Table Grid"; t.autofit = False
    for i, col in enumerate(df.columns):
        t.rows[0].cells[i].text = str(col); t.rows[0].cells[i].paragraphs[0].runs[0].bold = True
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, x in enumerate(row): cells[i].text = str(x)
    grid = t._tbl.tblGrid.findall(qn("w:gridCol"))
    for i, gc in enumerate(grid):
        gc.set(qn("w:w"), str(int(widths[i] * 1440)))
    for row in t.rows:
        for i, cell in enumerate(row.cells):
            cell.width = Inches(widths[i])
            for p in cell.paragraphs:
                for run in p.runs: run.font.size = Pt(size)
    d.add_paragraph()


km_p, km_l = get("PCA10", "K-means", "k=6"), get("LDA5", "K-means", "k=6")
w_p, w_l = get("PCA10", "Hierarchical", "ward"), get("LDA5", "Hierarchical", "ward")
av_p, av_l = get("PCA10", "Hierarchical", "average"), get("LDA5", "Hierarchical", "average")
s6_l, s6_p = get("LDA5", "SOM", "10x10 -> 6"), get("PCA10", "SOM", "10x10 -> 6")
f = fcm.set_index(["space", "m"])
best_db = dbs.sort_values("ari").iloc[-1]
a2, a3 = a.loc[2], a.loc[3]

# =============================================================== clustering
H("Clustering Methods")
H("Setup", 2)
P("Clustering looks for groups in the data without using the diagnosis. We ran five methods on the same 2,000 "
  "training records that Phase 1 used for its 2D embeddings, so the results can be drawn on the same maps. The test "
  "set is not used. Before clustering, the 131 features are imputed, standardised and clipped at ±5 standard "
  "deviations, with every step fit on the training 80% only. Each method runs in two spaces:")
B(" the first 10 principal components (fully unsupervised; they keep "
  f"{pd.read_csv(ROOT / 'results/models/m2/pca_variance.csv').cumulative.iloc[9]:.0%} of the variance).", "PCA10:")
B(" the 5 linear discriminants. LDA is fit with class labels (on training records outside the 2,000), so "
  "clusters found in this space are not fully unsupervised. It shows how well clustering can do once the space is "
  "arranged by diagnosis.", "LDA5:")
P("The class labels are used only afterwards, to score the clusters. Internal scores (silhouette, higher is better; "
  "Davies-Bouldin, lower is better) measure how compact and separated the clusters are. External scores (adjusted "
  "Rand index, ARI, and normalised mutual information, NMI; 0 = chance, 1 = perfect) measure agreement with the six "
  "diagnoses. The number of clusters is fixed at k = 6 where a method needs it, to match the six classes.")

H("Hierarchical agglomerative clustering", 2)
P("Agglomerative clustering starts with every record as its own cluster and repeatedly merges the two closest "
  "clusters. The linkage decides what 'closest' means: Ward merges the pair that increases the within-cluster "
  "variance least, average linkage uses the mean distance between all pairs of points, and complete linkage uses "
  "the largest distance. Cutting the tree (dendrogram) at a chosen height gives the clusters.")
P(f"Ward linkage gives the most useful partition (ARI {w_p.ari:.2f} on PCA10, {w_l.ari:.2f} on LDA5). Average linkage "
  f"fails in both spaces: it puts {av_p.largest_cluster_frac:.0%} (PCA10) and {av_l.largest_cluster_frac:.0%} (LDA5) "
  f"of the records into one cluster and gives the remaining clusters to a handful of outliers (ARI ≈ 0). Its high "
  f"silhouette ({av_l.silhouette:.2f} on LDA5) is misleading: a few far-away outliers are 'well separated' from one "
  f"giant cluster. Complete linkage sits in between. This shows that a good internal score does not mean a "
  f"useful partition.")
fig("41_hierarchical_dendrogram.png", "Figure 41. Ward dendrograms (last 30 merges) with the cut that leaves 6 clusters.")

H("K-means", 2)
P("K-means places k centres and alternates two steps until nothing changes: assign each record to its nearest "
  "centre, then move each centre to the mean of its records. It minimises the within-cluster sum of squared "
  "distances (inertia) and assumes round clusters of similar size.")
bk = kk.loc[kk.groupby("space").silhouette.idxmax()].set_index("space")
P(f"Neither the elbow nor the silhouette points clearly to six clusters (Figure 40). The inertia curve has no sharp "
  f"bend, and the silhouette is highest at k = {int(bk.loc['PCA10','k'])} in both spaces, falling to "
  f"{km_p.silhouette:.2f} (PCA10) and {km_l.silhouette:.2f} (LDA5) at k = 6. With k = 6, K-means reaches ARI "
  f"{km_p.ari:.2f} on PCA10 and {km_l.ari:.2f} on LDA5. In the LDA space, ARI peaks exactly at k = 6, because LDA has "
  f"already arranged the space by diagnosis.")
fig("40_kmeans_elbow_silhouette.png", "Figure 40. K-means for k = 2 to 10: elbow, silhouette and (as a check only) ARI against the true class.")

H("Fuzzy c-means", 2)
P("Fuzzy c-means (written in NumPy) is a soft version of K-means: every record belongs to every cluster with a "
  "membership u between 0 and 1, and each record's memberships sum to 1. It alternates between moving each centre "
  "to the membership-weighted mean, c_k = Σ u_ik^m x_i / Σ u_ik^m, and updating the memberships from the distances, "
  "u_ik = 1 / Σ_j (d_ik / d_ij)^(2/(m−1)). The fuzzifier m > 1 controls how soft the result is. As a check, with m = 1.1 "
  f"the partition matches K-means almost exactly (ARI between the two {f.loc[('PCA10',1.1),'ari_vs_kmeans']:.2f} on "
  f"PCA10 and {f.loc[('LDA5',1.1),'ari_vs_kmeans']:.2f} on LDA5).")
P(f"The partition coefficient (1 = crisp, 1/k = {1/6:.3f} = completely fuzzy) shows the effect of m. On LDA5 it "
  f"falls from {f.loc[('LDA5',1.5),'partition_coefficient']:.2f} at m = 1.5 to {f.loc[('LDA5',2.0),'partition_coefficient']:.2f} "
  f"at m = 2 and {f.loc[('LDA5',2.5),'partition_coefficient']:.2f} at m = 2.5, while ARI stays near 0.5. At m = 2.5 some centres merge, so only "
  f"{int(f.loc[('LDA5',2.5),'n_clusters'])} distinct clusters remain. On PCA10 it is "
  f"already {f.loc[('PCA10',1.5),'partition_coefficient']:.2f} at m = 1.5 and exactly {f.loc[('PCA10',2.0),'partition_coefficient']:.3f} "
  "at m = 2 and 2.5: every record belongs equally to every cluster, so the centres have collapsed onto the data mean. "
  "This is a known weakness of fuzzy c-means in higher dimensions, where distances become similar, and a sign that "
  "PCA10 has no clear cluster structure. Among the 200 most ambiguous records on LDA5 (Figure 42), IAVB "
  f"({amb['IAVB']:.1%}) and PAC ({amb['PAC']:.1%}) appear at about twice their normal share. RBBB is the largest "
  f"group ({amb['RBBB']:.1%}), close to its normal share.")
fig("42_fcm_memberships.png", "Figure 42. Fuzzy c-means on LDA5: memberships of every record (m = 2), the distribution of each record's highest membership for m = 1.5, 2 and 2.5, and the classes of the 200 most ambiguous records.")

H("Self-organising map (SOM)", 2)
P("The SOM (written in NumPy) is a 10 × 10 grid of nodes, each holding a weight vector, trained by competitive "
  "learning. For each record, the closest node (best-matching unit) wins, and it and its grid neighbours move toward "
  "the record. The step size and the neighbourhood both shrink over 20 epochs, so the map first orders itself "
  "globally, then fine-tunes. Neighbouring nodes end up representing similar records. For the comparison table, the "
  "100 nodes are grouped into 6 clusters by Ward linkage on their weights.")
P(f"The quantization error (mean distance to the best-matching unit) falls steadily during training, to "
  f"{som.loc['LDA5','quantization_error']:.2f} on LDA5, and the topographic error is {som.loc['LDA5','topographic_error']:.2f} "
  f"(share of records whose two closest nodes are not grid neighbours). On LDA5 the class map shows clear regions "
  f"for AF, RBBB, IAVB and NSR, with SB and PAC in mixed areas, and the U-matrix shows the borders between them "
  f"(Figure 43). Grouping the nodes into 6 clusters gives the best ARI of all methods on LDA5 ({s6_l.ari:.2f}).")
fig("43_som_umatrix_classmap.png", "Figure 43. SOM on LDA5: U-matrix (dark = large distance between neighbouring nodes), hits per node, and the majority class of each node.")

H("DBSCAN", 2)
P("DBSCAN defines clusters as dense regions: a point with at least min_samples neighbours within distance eps is a "
  "core point, clusters grow by connecting core points, and points in sparse regions are labelled noise. It needs no "
  "k and finds clusters of any shape. eps was taken from the knee of the k-distance plot (Figure 44), for "
  "min_samples = 5, 10 and 20, and then varied from 0.5 to 2 times the knee value.")
P("At the knee, DBSCAN finds a single cluster plus 1–3% noise in every setting and both spaces (ARI ≈ 0). Smaller "
  f"eps values only turn more records into noise; the best setting in the whole sweep reaches ARI {best_db.ari:.2f} "
  f"with {best_db.noise_frac:.0%} of the records marked as noise. This is a finding, not a bug: DBSCAN needs dense "
  "groups separated by sparse gaps, and the six diagnoses overlap continuously with no low-density gap between them.")
fig("44_dbscan_kdistance.png", "Figure 44. k-distance plots with the knee used as eps for min_samples = 5, 10 and 20.")

H("Comparison", 2)
show = c.copy()
show = show[~show.setting.str.startswith("min_samples=5,") & ~show.setting.str.startswith("min_samples=20")]
show["Setting"] = show.setting.str.replace(r", eps=", " eps=", regex=True)
fmt = lambda v: "–" if pd.isna(v) else f"{v:.2f}"
short = {"Hierarchical": "Hierarch.", "Fuzzy c-means": "Fuzzy c-m.", "K-means": "K-means", "SOM": "SOM", "DBSCAN": "DBSCAN"}
show["Setting"] = show.Setting.str.replace("min_samples", "minPts").str.replace("10x10 -> 6 groups", "100 nodes -> 6").str.replace("10x10 nodes", "100 nodes")
tab = pd.DataFrame({"Space": show.space, "Method": show.method.map(short), "Setting": show.Setting,
                    "Clusters": show.n_clusters.astype(int), "Largest": show.largest_cluster_frac.map("{:.0%}".format),
                    "Silh.": show.silhouette.map(fmt), "DB": show.davies_bouldin.map(fmt),
                    "ARI": show.ari.map("{:.2f}".format), "NMI": show.nmi.map("{:.2f}".format),
                    "Time (s)": show.runtime_s.map("{:.2f}".format)}).sort_values(["Space", "Method", "Setting"], ascending=[False, True, True])
table(tab, "Table B1. Clustering methods on the 2,000 training records (k = 6 where needed). Silh. = silhouette, "
           "DB = Davies-Bouldin, Largest = share of records in the biggest cluster. DBSCAN: minPts = min_samples, eps from the k-distance knee.",
      [0.6, 0.8, 1.35, 0.6, 0.6, 0.5, 0.45, 0.45, 0.45, 0.5])
fig("46_before_after_LDA5.png", "Figure 46. Before and after clustering (LDA5), drawn on the Phase 1 t-SNE map of the same records. Each cluster takes the colour of the class it overlaps most (one-to-one matching), so matching colours mean agreement.", 6.5)
fig("45_before_after_PCA10.png", "Figure 45. The same comparison for clusters formed in the unsupervised PCA10 space.", 6.5)
fig("47_clustering_ari_summary.png", "Figure 47. Agreement with the true diagnoses (ARI) for every method in both spaces.", 5.2)
P("Four conclusions:")
B(f" in the unsupervised PCA10 space the best ARI is {c[c.space=='PCA10'].ari.max():.2f}. The six diagnoses do not form "
  "natural clusters in the feature space; they overlap, as the Phase 1 embeddings already showed.", "The classes are not natural clusters:")
B(f" in the LDA5 space, the centroid-based methods (K-means {km_l.ari:.2f}, SOM {s6_l.ari:.2f}, fuzzy c-means "
  f"{f.loc[('LDA5',1.5),'ari']:.2f}, Ward {w_l.ari:.2f}) recover the diagnoses moderately well. That structure comes "
  "from the labels LDA used, so it is not an unsupervised discovery.", "Supervised reduction helps a lot:")
B(" on PCA10, AF is the easiest class for K-means, fuzzy c-means and the SOM. On LDA5, K-means, Ward, fuzzy "
  "c-means and the SOM recover most classes moderately well, and PAC is the weakest.", "Some classes are easier than others:")
B(" methods that assume dense, separated groups (DBSCAN, average and complete linkage) fail, and high silhouette "
  "values can hide a useless partition. Clustering alone could not diagnose these conditions; supervised models are "
  "needed.", "Density and outlier-sensitive methods fail:")

# =============================================================== ANFIS
H("ANFIS (Adaptive Neuro-Fuzzy Inference System)")
P("ANFIS combines a fuzzy rule base with a neural network that learns the rules' parameters. We implemented a "
  "first-order Takagi-Sugeno ANFIS in PyTorch with five layers:")
for lead, t in [("Fuzzification: ", "each input gets two Gaussian membership functions, 'low' and 'high', with a learnable centre and width."),
                ("Rules: ", "one rule for every combination of membership functions; a rule's firing strength is the product of its memberships."),
                ("Normalisation: ", "firing strengths are divided by their sum, so they add up to 1."),
                ("Consequents: ", "each rule has its own linear model of the inputs, giving one score per class."),
                ("Output: ", "the rule outputs are averaged, weighted by normalised firing strength, and a softmax turns them into class probabilities.")]:
    B(t, lead)
P("All parameters (centres, widths and consequents) are trained together by the Adam optimiser on class-weighted "
  "cross-entropy. Training stops when the loss on a 15% validation split of the training fold has not improved for "
  "25 epochs, and the best epoch's weights are kept.")
P("The number of rules is (membership functions)^(inputs). With the 59 selected features that would be 2^59 rules, "
  "so ANFIS runs on the 5 LDA components: 2^5 = 32 rules and 1,172 parameters. The full chain (impute, standardise, "
  "clip, LDA, ANFIS) is refit inside each training fold and scored on the shared 5 folds.")
tab2 = pd.DataFrame({
    "Model (input: LDA, 5 dims)": ["ANFIS, 2 MFs (32 rules)", "ANFIS, 3 MFs (243 rules)", "Logistic regression (Phase 1)", "MLP (Phase 1)"],
    "CV macro-F1": [f"{a2.f1_macro_val_mean:.3f} ± {a2.f1_macro_val_std:.3f}", f"{a3.f1_macro_val_mean:.3f} ± {a3.f1_macro_val_std:.3f}",
                    f"{ref.loc['logreg','CV F1 (b)']:.3f}", f"{ref.loc['mlp','CV F1 (b)']:.3f}"],
    "Train macro-F1": [f"{a2.f1_macro_train_mean:.3f}", f"{a3.f1_macro_train_mean:.3f}",
                       f"{ref.loc['logreg','CV F1 (b)'] + ref.loc['logreg','train-CV gap (b)']:.3f}",
                       f"{ref.loc['mlp','CV F1 (b)'] + ref.loc['mlp','train-CV gap (b)']:.3f}"],
    "CV accuracy": [f"{a2.accuracy_val_mean:.3f}", f"{a3.accuracy_val_mean:.3f}", "–", "–"],
    "CV ROC-AUC (macro)": [f"{a2.roc_auc_macro_val_mean:.3f}", f"{a3.roc_auc_macro_val_mean:.3f}", "–", "–"],
    "Flag": [a2.flag, a3.flag, ref.loc["logreg", "flag (b)"], ref.loc["mlp", "flag (b)"]]})
table(tab2, "Table B2. ANFIS, 5-fold CV on the training 80%, compared with Phase 1 models on the same LDA input. Test scores are reported in the evaluation section.",
      [1.9, 1.05, 0.9, 0.8, 0.9, 0.55])
P(f"ANFIS with 32 rules reaches CV macro-F1 {a2.f1_macro_val_mean:.3f} ± {a2.f1_macro_val_std:.3f} "
  f"(accuracy {a2.accuracy_val_mean:.3f}, ROC-AUC {a2.roc_auc_macro_val_mean:.3f}), close to logistic regression "
  f"({ref.loc['logreg','CV F1 (b)']:.3f}) and the MLP ({ref.loc['mlp','CV F1 (b)']:.3f}) on the same input. Its train–CV "
  f"gap is {a2.f1_macro_train_mean - a2.f1_macro_val_mean:.3f}, so it is not overfitting. With three membership "
  f"functions (243 rules, 8,778 parameters) the CV score drops to {a3.f1_macro_val_mean:.3f}: more rules add parameters "
  "but no accuracy, and only early stopping keeps the gap small. The out-of-fold confusion matrix (Figure 49b) shows "
  "that AF, SB and RBBB are recognised best. PAC is most often mistaken for AF "
  f"({cm.loc['PAC','AF']} records) and then normal rhythm ({cm.loc['PAC','NSR']}). IAVB errors are spread across SB "
  f"({cm.loc['IAVB','SB']}), PAC ({cm.loc['IAVB','PAC']}) and normal rhythm ({cm.loc['IAVB','NSR']}).")
fig("48_anfis_training_mfs.png", "Figure 48. ANFIS training curve (early stopping) and the learned 'low' and 'high' membership functions on each LDA input.", 6.5)
fig("49b_anfis_confusion_cv.png", "Figure 49b. ANFIS out-of-fold confusion matrix over the 5 folds (counts and recall).", 5.8)
H("Learned rules", 2)
P("Each LDA input is a weighted mix of the original features; the features with the largest weights are:")
for _, r in top.iterrows():
    B(f" {r.top_features.split(', ')[0].split(' (')[0]}, {r.top_features.split(', ')[1].split(' (')[0]}, "
      f"{r.top_features.split(', ')[2].split(' (')[0]} ({r.explained_ratio:.0%} of the between-class variance).", f"{r.component}:")
P("The rules that cover the most training records, read in plain language (the THEN part is the class the rule's "
  "linear model favours at the rule's own centre):")
for _, r in rules.head(6).iterrows():
    B(f" IF {r['if']} THEN {r.then_class} (p = {r.then_prob:.2f}); covers {r.coverage:.0%} of the records.", f"R{r.rule}:")
P("Six rules, each voting for a different diagnosis, cover about half of the records. The rule for AF is the one "
  "where every input is 'low', which matches AF sitting apart from the other classes on LD1 in the LDA plots. This "
  "readability is ANFIS's main advantage over the MLP. Its main weakness is the exponential rule count, which "
  "forces a strong reduction of the input first.")
fig("49_anfis_rules.png", "Figure 49. The 12 rules with the highest coverage and the class each rule favours.", 6.0)
H("Limitations", 2)
for t in ["LDA5 uses class labels, so the clustering results in that space are not fully unsupervised; only the PCA10 results are.",
          "Clustering runs on the 2,000-record subsample so that all methods (including O(n²) hierarchical clustering) use the same points.",
          "ANFIS's rules are about LDA components, not original features, so explaining a rule needs one extra step through the LDA weights.",
          "As in Phase 1, class and source database are partly confounded (for example, SB records come from one source), so some structure may reflect the recording site."]:
    B(" " + t)
out = ROOT / "report/sections/P2_B_sections.docx"; d.save(out); print(out)
