# Clustering Algorithms – Metrics Repository

Comprehensive evaluation metrics for unsupervised clustering algorithms.

---

## Algorithms in This Section

- **K-Means** – Centroid-based spherical clusters.
- **DBSCAN** – Density-based; finds arbitrary shapes + noise.
- **Hierarchical Clustering** – Tree-based nested partitions.
- **Gaussian Mixture Models** – Probabilistic soft clustering.

---

## Two Evaluation Realities

### With Ground Truth (External Metrics)
Use when true labels available (for benchmarking):
- **ARI** – Adjusted Rand Index (chance-corrected)
- **NMI** – Normalized Mutual Information
- **FMI** – Fowlkes-Mallows Index
- **V-measure** – Homogeneity + Completeness

### Without Ground Truth (Internal Metrics)
Use for real deployments where labels unknown:
- **Silhouette** – Cohesion vs. separation
- **Calinski-Harabasz** – Variance ratio
- **Davies-Bouldin** – Similarity minimization
- **Inertia** – Within-cluster sum of squares

---

## Metric Selection by Goal

| Goal | Metric |
|------|--------|
| Compare to known labels | ARI, NMI |
| Choose k (unlabeled) | Silhouette, CH index |
| Compactness & separation | Silhouette, DBI |
| Many clusters, regularization | Gap statistic |
| Stability across runs | Bootstrap ARI |

---

## Important Caveats

- No universal "best": Metrics optimize different properties.
- Spherical bias: Silhouette/CH favor globular clusters → penalize density-based shapes.
- Always validate with **domain knowledge**; metrics can mislead.
- For DBSCAN, noise points need special handling in metrics.

---

Navigate to each algorithm folder for deep-dive materials: formulas, ASCII visuals, edge cases, and interview questions.
