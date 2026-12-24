# Track B: facts for the paper and the discussion

Facts only, on purpose. The paper text must be written by us in our own words (plan, section 5).
Every number below comes from the CSVs in this folder; rerun `scripts/run_p2_clustering.py` and
`scripts/run_p2_anfis.py` to regenerate.

## Experimental setup (clustering)
- Records: the shared 2,000-record stratified training subsample (`results/data/subsample_ids.json`). Test set never used.
- Preprocessing, fit on the training 80%: median imputation, standardisation, clip at ±5 sd.
- Spaces: PCA with 10 components (unsupervised, 66% of the variance); LDA with 5 components (fit with labels, on the
  training records outside the subsample).
- k = 6 for K-means, hierarchical, fuzzy c-means and the SOM grouping.
- Hierarchical: Ward, average, complete linkage.
- Fuzzy c-means (own NumPy): m = 1.5, 2.0, 2.5; m = 1.1 as the K-means sanity check; tol 1e-5, max 300 iterations.
- SOM (own NumPy): 10 × 10 grid, 20 epochs, learning rate 0.5 → 0.01, Gaussian neighbourhood σ 5 → 0.5, PCA-plane
  initialisation; nodes grouped into 6 by Ward linkage on the weights.
- DBSCAN: eps = knee of the k-distance plot; min_samples = 5, 10, 20; eps sweep 0.5–2 × knee.
- Scores: silhouette, Davies-Bouldin (internal); ARI, NMI vs true class (external); runtime.

## Clustering results (ARI vs true class)
| Method | PCA10 | LDA5 |
|---|---|---|
| K-means, k=6 | 0.20 | 0.56 |
| Hierarchical, Ward | 0.24 | 0.49 |
| Hierarchical, average | 0.00 (99% in one cluster) | 0.00 (100%) |
| Hierarchical, complete | 0.02 | 0.21 |
| Fuzzy c-means, m=1.5 / 2 / 2.5 | 0.26 / 0.12 / 0.14 | 0.53 / 0.49 / 0.51 |
| SOM, 100 nodes → 6 groups | 0.19 | 0.58 |
| DBSCAN, knee eps | ≈ 0 (1 cluster, 1–3% noise) | ≈ 0 (1 cluster, 1–2% noise) |

- Sanity check: FCM m = 1.1 vs K-means ARI = 0.94 (PCA10), 0.97 (LDA5).
- FCM on PCA10: partition coefficient 0.20 at m = 1.5 and exactly 1/6 = 0.167 at m = 2 and 2.5 (completely fuzzy).
- K-means silhouette is highest at k = 2 in both spaces; on LDA5 the ARI peaks at k = 6.
- SOM on LDA5: quantization error 1.24, topographic error 0.15.
- Best DBSCAN setting in the whole sweep: ARI 0.21, but 23% of the records marked as noise.
- PCA10: AF is the easiest class for K-means, fuzzy c-means and the SOM (SOM keeps only 34% of RBBB in one group).
- LDA5: K-means, Ward, fuzzy c-means and the SOM recover most classes moderately well; PAC is the weakest.
- FCM on LDA5 at m = 2.5: centres merge, 4 distinct clusters.
- 200 most ambiguous FCM records (LDA5, m = 2): RBBB 26.5%, IAVB 23.5%, PAC 21.5% (IAVB and PAC about twice their normal share).
- ANFIS errors: PAC -> AF 57, PAC -> NSR 42; IAVB -> SB 45, PAC 38, NSR 35.

## ANFIS
- First-order Takagi-Sugeno, PyTorch; inputs = 5 LDA components; 2 Gaussian MFs per input → 32 rules, 1,172 parameters.
- Adam (lr 0.01, weight decay 1e-4), batch 256, class-weighted cross-entropy, early stopping (15% validation split of
  the training fold, patience 25, best weights restored).
- 5-fold CV (training 80%): macro-F1 0.756 ± 0.012, train 0.794 (gap 0.038, flag ok), accuracy 0.788, macro ROC-AUC 0.951.
- 3 MFs (243 rules, 8,778 parameters): CV macro-F1 0.744 ± 0.005, train 0.802.
- Same LDA input, Phase 1: logistic regression 0.763, MLP 0.768.
- Out-of-fold recall: AF 0.89, SB 0.85, RBBB 0.83, NSR 0.75, IAVB 0.72, PAC 0.64.
- Top rules: all-low inputs → AF (p 0.73); LD1 high, LD2 high → RBBB (p 0.70); LD1 high, LD3 high → IAVB (p 0.74).

## Figures (results/figures)
40 K-means elbow/silhouette · 41 Ward dendrograms · 42 FCM memberships · 43 SOM U-matrix + class map ·
43b SOM quantization error · 44 DBSCAN k-distance · 45/46 before-after (PCA10 / LDA5) · 47 ARI summary ·
48 ANFIS training + MFs · 49 ANFIS rules · 49b ANFIS CV confusion matrix

## References to read and cite (open each one before citing)
- Jang, J.-S. R. (1993). ANFIS: Adaptive-network-based fuzzy inference system. IEEE Trans. SMC.
- Bezdek, J. C. (1981). Pattern Recognition with Fuzzy Objective Function Algorithms. Plenum.
- Kohonen, T. (1990). The self-organizing map. Proceedings of the IEEE.
- Ester, M. et al. (1996). A density-based algorithm for discovering clusters (DBSCAN). KDD.
- Ward, J. H. (1963). Hierarchical grouping to optimize an objective function. JASA.
- Hubert, L. & Arabie, P. (1985). Comparing partitions (ARI). Journal of Classification.
