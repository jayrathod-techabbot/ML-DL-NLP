# EDGE_CASES.md — UMAP Edge Cases & Practical Guidance

## Overview
This document addresses edge cases, limitations, and practical considerations when applying UMAP to real-world data. Topics include hyperparameter sensitivity, scalability, metric selection, out-of-sample extension, reproducibility, batch effects, categorical data, large-N handling, GPU acceleration, task-specific evaluation, cluster trade-offs, and failure modes.

---

## 1. Hyperparameter Sensitivity

### 1.1 n_neighbors Sensitivity
- **Too small (2–5)**:
  - Overfits to local noise; embedding becomes fragmented.
  - Small clusters may appear spurious.
  - Trustworthiness may be high locally, but continuity low globally.
- **Too large (200+)**:
  - Over-smooths; distinct clusters merge.
  - Resembles PCA or linear projection if manifold curvature is weak.
  - Sensitive to density variations: dense regions dominate connectivity.
- **Mitigation**: Sweep values on log scale; use elbow plots of trustworthiness vs. n_neighbors. Consider multi-scale embeddings (run multiple values, ensemble).

### 1.2 min_dist Sensitivity
- **Extremely small (0.0)**:
  - Points can collapse; numerical instability in optimization.
  - Clusters may appear as point clouds without discernible structure.
  - Difficult to interpret visually.
- **Extremely large (1.0+)**:
  - Strong repulsion creates uniform grid-like layout.
  - Loses local density information; clusters forced apart unnaturally.
  - May exaggerate separation of noise clusters.
- **Mitigation**: Use min_dist in [0.01, 0.5]; adjust interactively based on visualization goals.

### 1.3 Metric Choice Sensitivity
- **Euclidean**: Assumes isotropic distances; sensitive to irrelevant features.
- **Cosine**: Invariant to magnitude; good for embeddings (e.g., word2vec), but insensitive to vector length differences.
- **Correlation**: Removes mean; sensitive to shape, not amplitude.
- **Manhattan/Chebyshev**: Less sensitive to outliers than Euclidean.
- **Minkowski with varying p**: Can tune sensitivity to large deviations.
- **Custom metric**: Must satisfy symmetry and triangle inequality for meaningful topology; can break assumptions if not a metric.
- **Mitigation**: Preprocess features (standardize/normalize); compare multiple metrics via downstream task accuracy.

---

## 2. Scalability and Approximate Nearest Neighbors (ANN)
- **Complexity**: UMAP is O(N log N) with good ANN; brute-force is O(N²).
- **ANN Backends**: UMAP can use NMSLIB, FAISS, Annoy, HNSW, or PyNNDescent (default in umap-learn).
- **Trade-offs**:
  - Approximate NN introduces errors in graph construction.
  - May miss long-range connections, affecting global topology.
  - Recall vs. speed trade-off controlled by `n_neighbors` and ANN parameters.
- **Parameter Tuning**:
  - `n_neighbors` larger → ANN search more challenging (more candidates).
  - Low recall ANN can fragment neighborhoods; monitor local trustworthiness.
- **Memory**: ANN indices consume memory; for N > 1M, consider batch transforms or incremental methods.

---

## 3. Metric Selection Guidance
- **Euclidean**: Default for low-dimensional numeric data; after PCA whitening.
- **Cosine**: Text embeddings, TF-IDF vectors, normalized deep features.
- **Correlation**: Gene expression, time-series (shape-based similarity).
- **Mahalanobis**: When features have known covariance (requires invertible cov matrix).
- **Precomputed**: Provide a distance matrix for small N (<10k); be mindful of O(N²) memory.
- **Composite metrics**: Weighted combinations of metrics can encode domain knowledge; ensure triangle inequality holds or risk distorted topology.

---

## 4. Supervised and Semi-Supervised UMAP
- **Label information**: Can be incorporated via:
  - Weighting edges by label agreement (penalize edges between different classes).
  - Using a supervised metric that includes label difference in distance.
  - Initializing with PCA on class means to encourage class separation.
- **Trade-off**: Too much supervision can destroy natural manifold structure; treat as regularizer.
- **Semi-supervised**: Use known labels to fix certain points during optimization; propagate labels from embedded space via graph diffusion.

---

## 5. Out-of-Sample Extension via transform
- **Method**: UMAP supports embedding new points via:
  - Find k-nearest neighbors in original training set.
  - Use fuzzy set membership to initialize position in embedding.
  - Optimize only the new point’s coordinates with training points fixed.
- **Limitations**:
  - Not a true function; transform depends on training set neighbors.
  - Accuracy degrades if new point is far from training manifold.
  - No guarantee of consistency with a potential true out-of-sample manifold extension.
- **Best practices**: Use same preprocessing; monitor neighborhood consistency; consider retraining periodically.

---

## 6. Reproducibility (random_state)
- **Sources of randomness**:
  - Initialization (spectral or random).
  - Stochastic SGD (mini-batch order, negative sampling).
  - Approximate NN (some backends are non-deterministic).
- **Ensuring reproducibility**:
  - Set random_state integer in UMAP.
  - Use deterministic ANN backends (e.g., brute-force for small N).
  - Fix numpy random seed and Python hash seed.
- **Note**: Different runs may yield rotations or reflections of the embedding; metrics like trustworthiness should be stable, but cluster labels may permute.

---

## 7. Batch Effects in Single-Cell RNA (scRNA-seq)
- **Problem**: Technical variation (batch) confounds biological signal; naive UMAP may separate batches rather than cell types.
- **Mitigation**:
  - Integrate batches first (Harmony, Seurat integration, BBKNN).
  - Use batch-aware metrics or correction before UMAP.
  - Run UMAP on corrected latent space (e.g., from scVI).
- **UMAP as final visualization**: After correction, UMAP reveals biological clusters; but may still reflect residual batch structure if correction incomplete.
- **Evaluation**: Check mixing metrics (kBET, LISI) alongside clustering.

---

## 8. Categorical Features
- **Challenge**: UMAP requires a distance metric; categorical variables need encoding.
- **Options**:
  - One-hot encoding → Euclidean distance (sensitive to dimensionality).
  - Embed categories via entity embeddings (learned), then Euclidean.
  - Use Hamming distance for multi-hot or string categories.
  - Gower distance (mixed numeric/categorical) — but not always a metric; may violate triangle inequality.
- **Impact**: Poor encoding can distort manifold; interpret distances cautiously.

---

## 9. Handling Large N (>1M)
- **Memory**: Full distance matrix impossible; rely on sparse NN graph.
- **ANN**: Use FAISS (GPU) or HNSW (CPU) for fast search.
- **Batching**: UMAP’s transform can embed subsets, but global layout may drift.
- **Alternatives**:
  - Use PCA to reduce to ~50–100 dimensions first, then UMAP.
  - Use incremental/streaming methods (e.g., UMAP’s partial_fit if available).
  - Subsample, fit UMAP, then transform the rest.
- **Trade-off**: Accuracy vs. speed/memory; validate on a held-out sample.

---

## 10. GPU Options (cuML/cuUMAP)
- **RAPIDS cuML**:
  - Provides GPU-accelerated UMAP via cuML.
  - Uses FAISS for GPU-accelerated NN search.
  - Significant speedups for large N (100k–10M) with appropriate GPU memory.
- **Limitations**:
  - Requires NVIDIA GPU and RAPIDS environment.
  - May not support all distance metrics.
  - Random state reproducibility may differ from CPU.
- **Best for**: Large-scale exploratory analysis; iterative hyperparameter tuning on big data.

---

## 11. Evaluation for Different Tasks

### 11.1 Visualization
- Prioritize: Trustworthiness (local), continuity, visual cluster separation.
- Metric: Qualitative + trustworthiness (k=10–30).
- Avoid over-tuning for aesthetics; maintain fidelity to original structure.

### 11.2 Clustering Pre-processing
- Prioritize: Cluster separation (silhouette), stability under perturbation.
- Evaluate: Cluster recovery (adjusted Rand index) if labels available.
- Test sensitivity to min_dist; choose value that maximizes ARI or silhouette.

### 11.3 Classification Pre-processing
- Prioritize: Downstream classifier accuracy, k-NN accuracy on embedding.
- Metric: Accuracy, F1, AUC compared to original features.
- Cross-validate hyperparameters on downstream task.

### 11.4 Regression Pre-processing
- Prioritize: R², RMSE using embedding as features.
- Compare to baseline (e.g., PCA features).

### 11.5 Anomaly Detection
- Prioritize: AUC-ROC on outlier detection using embedding distances or density.
- Measure precision at top k anomalies.

---

## 12. Cluster Tightness vs. Separation Trade-off
- **Tight clusters (low min_dist)**:
  - Pros: Easy to see cohesive groups; good for dense data.
  - Cons: May hide sub-clusters; density differences obscured.
- **Separated clusters (high min_dist)**:
  - Pros: Clear boundaries; good for downstream clustering algorithms.
  - Cons: May create artificial gaps; fragment natural continua.
- **Balanced approach**: Use interactive exploration; consider multiple min_dist values for different audiences (visual vs. algorithmic).

---

## 13. When UMAP Fails (and What to Do Instead)

### 13.1 Linear or Near-Linear Structure
- **Signs**: PCA captures >95% variance in few components; UMAP embedding looks like a stretched line or plane.
- **Better choice**: PCA or t-SNE (t-SNE may also show linear structure but less obviously). UMAP assumes nonlinear manifold; if data are intrinsically high-D (no low-D manifold), UMAP may produce misleading layouts.
- **Test**: Compare reconstruction error of PCA vs. UMAP neighborhood preservation.

### 13.2 Uniform Random Noise
- **Signs**: No discernible clusters; UMAP produces blob or fragmented dust.
- **Interpretation**: No meaningful low-D structure; any embedding is arbitrary.
- **Action**: Report lack of structure; avoid over-interpreting clusters.

### 13.3 High Noise-to-Signal Ratio
- **Signs**: Changing random_state drastically changes layout; low trustworthiness across runs.
- **Mitigation**: Denoise first (autoencoders, PCA smoothing); increase n_neighbors to average over noise.

### 13.4 Severe Class Imbalance
- **Signs**: Small classes get absorbed into larger neighbors; invisible in embedding.
- **Mitigation**: Balance dataset; use supervised/semi-supervised UMAP; adjust class weights in metric.

### 13.5 Wrong Metric for Data Type
- **Signs**: Embedding shows artifacts (stripes, grids) not present in data.
- **Mitigation**: Validate metric choice; try alternative metrics; inspect k-NN graph quality.

### 13.6 Violated Manifold Assumption
- **Signs**: Neighborhoods in low-d do not reflect neighborhoods in high-d despite tuning.
- **Interpretation**: Data may not lie on a low-D manifold (e.g., high intrinsic dimensionality).
- **Action**: Consider feature engineering, domain-specific embeddings, or non-manifold methods (e.g., autoencoders).

---

## 14. Practical Checklist Before Running UMAP
1. Preprocess data (standardize/normalize) appropriately for chosen metric.
2. Remove/impute missing values.
3. Consider PCA pre-reduction to 50–100 dimensions for speed and noise reduction.
4. Choose ANN backend and parameters for scalability.
5. Set random_state for reproducibility.
6. Start with n_neighbors=15, min_dist=0.1, metric=’euclidean’.
7. Evaluate with trustworthiness and downstream task performance.
8. Sweep hyperparameters systematically if results are critical.
9. For large N, validate on a sample before full run.
10. Document preprocessing and hyperparameters for future comparison.

---

*Date: 2026-04-24*
*Document: EDGE_CASES.md — UMAP Edge Cases and Practical Guidance*