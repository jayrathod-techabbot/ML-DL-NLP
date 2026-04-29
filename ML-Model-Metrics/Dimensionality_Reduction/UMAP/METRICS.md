# METRICS.md — UMAP Dimensionality Reduction Evaluation

## Overview
UMAP (Uniform Manifold Approximation and Projection) is a nonlinear dimensionality reduction technique based on manifold learning and topological data analysis. Its strength lies in preserving both local and global structure through a rigorous mathematical foundation. This document covers the core metrics, assumptions, and evaluation strategies.

---

## 1. Manifold Assumption
- **Local Euclidean Structure**: Assumes data lie on a low-dimensional manifold embedded in high-dimensional space, locally homeomorphic to Euclidean space.
- **Smoothness**: The manifold is assumed smooth enough that local neighborhoods can be approximated by tangent spaces.
- **Intrinsic Dimensionality**: The true dimensionality of the manifold is much smaller than the ambient dimensionality.
- **Implication**: Distances within local neighborhoods are meaningful; global geodesic distances can be approximated via local connectivity.

---

## 2. Fuzzy Topological Structure
- **Fuzzy Simplicial Set**: A generalization of a simplicial complex where simplices have membership weights in [0,1], representing the certainty that a simplex belongs to the topological structure.
- **Local Fuzzy Sets**: For each point, define a fuzzy set over its neighbors via a probability distribution derived from distances.
- **Convert to Simplicial Set**: Take the 1-skeleton (weighted graph) and compute a fuzzy simplicial set by treating weights as connection strengths.
- **Topological Representation**: Each point’s neighborhood is encoded as a fuzzy simplex capturing local connectivity.

---

## 3. Simplicial Set Representation
- **Vertices**: Data points.
- **Edges**: Weighted connections between points; weight = membership strength.
- **Higher Simplices**: Conceptually present, but UMAP primarily uses the 1-skeleton (graph).
- **Weight Interpretation**: A weight near 1 indicates high likelihood of adjacency in the manifold; near 0 indicates unlikely connection.

---

## 4. High-D Fuzzy Simplicial Set Construction
1. **Local Metric Space**: For each point x_i, compute distances to all other points.
2. **Local Connectivity (ρ, σ)**:
   - ρ_i = distance to nearest neighbor (ensures local connectivity).
   - σ_i chosen such that Σ_j exp(-(d(x_i, x_j) - ρ_i) / σ_i) = log₂(n_neighbors).
   - This normalizes the local distribution to target cardinality `n_neighbors`.
3. **Fuzzy Set Membership**:
   - w_ij = exp(-(d(x_i, x_j) - ρ_i - ρ_j) / σ_i) — asymmetric.
   - Symmetrize: W_ij = w_ij + w_ji - w_ij * w_ji (fuzzy union) OR use probabilistic t-norm.
4. **Result**: A weighted graph representing the high-dimensional fuzzy simplicial set.

---

## 5. Low-D Fuzzy Simplicial Set Construction
- Same procedure applied to low-dimensional embedding points y_i ∈ ℝ^d (d ≪ D).
- Use fixed σ = 1 and ρ = 0 (since low-d space is uniform).
- Membership: v_ij = (1 + ||y_i - y_j||²)^(-1) — same functional form as Student-t distribution (heavy tails).
- Symmetrize similarly: V_ij = v_ij + v_ji - v_ij * v_ji.

---

## 6. Cross-Entropy Loss (Fuzzy Set Matching)
- **Objective**: Minimize cross-entropy between high-d fuzzy set (weights X) and low-d fuzzy set (weights Y):
  
  L = Σ_ij [ X_ij log(X_ij / Y_ij) + (1 - X_ij) log((1 - X_ij)/(1 - Y_ij)) ]

- **Equivalence to Attractive/Repulsive Forces**:
  - Attraction: when X_ij is high and Y_ij is low → pull y_i, y_j together.
  - Repulsion: when X_ij is low and Y_ij is high → push y_i, y_j apart.
- **Gradient**: Analytical gradients enable efficient optimization via stochastic gradient descent.
- **Smooth Approximation**: Log-squared loss often used in practice but CE is theoretically aligned with fuzzy set matching.

---

## 7. n_neighbors (Local vs. Global Structure)
- **Small n_neighbors (5–15)**:
  - Emphasizes local structure.
  - Preserves clusters and fine-grained neighborhoods.
  - More sensitive to noise; may fragment global layout.
- **Medium n_neighbors (15–50)**:
  - Balanced local–global trade-off.
  - Default range for many datasets.
- **Large n_neighbors (50–200+)**:
  - Emphasizes global topology.
  - Smoother manifold approximation; broader connectivity.
  - Risk of collapsing distinct clusters; may obscure local detail.
- **Interpretation**: Approximate number of nearest neighbors each point is connected to in the fuzzy simplicial set.

---

## 8. min_dist (Cluster Tightness vs. Separation)
- **Definition**: Minimum allowed distance between embedded points in the low-d representation.
- **Effect**:
  - **Small min_dist (0.0–0.1)**: Points can pack tightly; clusters appear dense and may overlap slightly. Good for visualization where cluster cohesion is desired.
  - **Medium min_dist (0.1–0.5)**: Balanced separation; clusters are visually distinct without excessive gaps.
  - **Large min_dist (0.5–1.0)**: Forces points apart; clusters are well-separated, may appear fragmented. Useful when downstream tasks require clear inter-cluster boundaries.
- **Trade-off**: Tight clusters (low min_dist) can obscure density differences; loose clusters (high min_dist) can exaggerate separation.

---

## 9. Key Evaluation Metrics

### 9.1 Trustworthiness (Local Structure Preservation)
- Measures extent to which local neighborhoods in high-d are preserved in low-d.
- For each point, compare k-NN sets in original vs. embedded space.
- Formula (normalized):
  T(k) = 1 - (2 / (n k (2n - 3k - 1))) * Σ_i Σ_{j ∈ NN_k^low(i)\NN_k^high(i)} (r(i,j) - k)
  where r(i,j) is rank of j among distances from i in high-d.
- Range [0,1]; higher = better local preservation.

### 9.2 Continuity (Global Preservation of Local Relations)
- Dual to trustworthiness: checks whether neighbors in low-d were neighbors in high-d.
- Less sensitive to outliers; emphasizes continuity of neighborhoods.
- Formula analogous to trustworthiness with roles reversed.

### 9.3 MRRE (Mean Relative Rank Error)
- Measures distortion in rank orders of pairwise distances.
- For each pair (i,j), compute relative rank error: |r_ij^high - r_ij^low| / (n - r_ij^high).
- Average over all pairs (or sampled pairs).
- Lower MRRE = better rank preservation; sensitive to global structure.

### 9.4 Classification Accuracy Post-Projection
- Use low-d embedding as features for a classifier (e.g., k-NN, SVM).
- Compare accuracy to using original high-d features.
- Drop in accuracy suggests loss of discriminative information.
- Useful when UMAP is used as preprocessing for supervised tasks.

### 9.5 Silhouette Score on Clusters (If Clustering UMAP Output)
- Apply clustering (e.g., HDBSCAN, k-Means) to UMAP embedding.
- Compute silhouette: s(i) = (b(i) - a(i)) / max(a(i), b(i)),
  where a(i) = mean intra-cluster distance, b(i) = mean nearest-cluster distance.
- Higher average silhouette indicates well-separated, cohesive clusters.
- Caution: silhouette favors convex clusters; UMAP often produces irregular shapes.

### 9.6 Embedding Evaluation for Downstream Tasks
- **Regression**: Predict target from embedding; R² or RMSE comparison.
- **Anomaly Detection**: Use embedding distance to detect outliers; compare AUC-ROC.
- **Link Prediction**: If graph data, evaluate AUC on held-out edges.
- **Visual Inspection**: Qualitative assessment of cluster separation, continuity, and global layout.

---

## 10. Relationship to t-SNE
- **Similarities**:
  - Both use attractive/repulsive optimization.
  - Both focus on local structure preservation.
  - Both produce low-d embeddings suitable for visualization.
- **Differences**:
  - **Global Structure**: UMAP better preserves global topology due to manifold-based initialization and cross-entropy loss.
  - **Scalability**: UMAP O(N log N) via ANN; t-SNE typically O(N²) or O(N log N) with Barnes–Hut, but UMAP faster in practice.
  - **Theoretical Foundation**: UMAP based on rigorous topological data analysis; t-SNE based on probability matching.
  - **Distance Preservation**: UMAP approximates geodesic distances; t-SNE approximates conditional probabilities.
  - **Out-of-Sample Extension**: UMAP supports transform; t-SNE requires re-training or approximations.
- **Practical Choice**: Use UMAP for large datasets and when global structure matters; t-SNE when fine local structure is paramount and N is moderate.

---

## 11. Hyperparameter Tuning Effects

### 11.1 n_neighbors
- Small values → fragmented global layout; better local detail.
- Large values → smoother global map; risk of cluster merging.
- Tuning strategy: Sweep 5–200 on log scale; evaluate trustworthiness + MRRE + downstream task performance.

### 11.2 min_dist
- Small values → dense clusters; may obscure density.
- Large values → sparse, well-separated clusters; may create artificial gaps.
- Tuning strategy: Grid 0.01–0.5; inspect visualization and silhouette.

### 11.3 metric
- Euclidean: Default; works for continuous, isotropic data.
- Cosine: Better for directional data (e.g., text embeddings).
- Correlation: Removes mean effects; good for gene expression.
- Custom: Domain-specific distances can capture intrinsic geometry.
- Tuning strategy: Choose based on data type; compare trustworthiness across metrics.

### 11.4 n_components
- Typically 2 or 3 for visualization.
- Larger values (e.g., 10–50) can be used for preprocessing; evaluate via downstream task accuracy.

### 11.5 random_state
- Affects initialization and optimization trajectory.
- Reproducibility: Fix seed for comparable runs.

### 11.6 learning_rate
- Too low → slow convergence; may get stuck.
- Too high → oscillations; unstable embedding.
- Rule of thumb: learning_rate ∝ 1 / n_neighbors; typical range 1–100.

---

## 12. Summary of Evaluation Strategy
1. **Local Preservation**: Trustworthiness (k=10–30) and continuity.
2. **Global Preservation**: MRRE and visual inspection of global layout.
3. **Downstream Performance**: Classification/regression accuracy on embedding.
4. **Cluster Quality**: Silhouette and cluster stability (if clustering).
5. **Robustness**: Sensitivity to random_state and hyperparameters.
6. **Speed/Memory**: Runtime and scalability for large N.

---

*Date: 2026-04-24*
*Document: METRICS.md — UMAP Evaluation Metrics*