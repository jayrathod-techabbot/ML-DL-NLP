# Dimensionality Reduction – Metrics Repository

Metrics and evaluation methods for unsupervised dimensionality reduction techniques.

---

## Algorithms in This Section

- **PCA** – Linear orthogonal projection maximizing variance.
- **t-SNE** – Non-linear, local-structure-preserving visualization.
- **UMAP** – Non-linear manifold learning, scalable, preserves both local & global.

---

## Evaluation Approaches

### 1. **Variance Retention** (PCA-specific)
- **Explained variance ratio** – % of total variance captured per component.
- **Cumulative variance** – Choose k to retain e.g., 95% variance.
- **Scree plot elbow** – Visual component selection.

### 2. **Reconstruction Error** (PCA, Autoencoders)
```
MSE_recon = ||X - X_reconstructed||²_F / n
```
Lower = better information preservation.

### 3. **Trustworthiness & Continuity** (Non-linear methods)
- **Trustworthiness**: Are k-nearest neighbors in original space still close in embedding?
- **Continuity**: Are neighbors in embedding close in original space?
- Range [0, 1]; >0.9 generally good.

### 4. **Downstream Task Performance**
- Train classifier on reduced features → measure accuracy/F1.
- Embedding quality = how well it preserves discriminative information.

### 5. **Visual Assessment**
- Cluster separation in 2D plot (if labels available).
- Structure preservation (e.g., Swiss roll → unrolled).

---

## Method Selection Guide

| If priority is... | Choose... |
|-------------------|-----------|
| Linear, fast, variance | PCA |
| Visualizing high-D data, local clusters | t-SNE |
| Visualizing + preserving global structure | UMAP |
| Very large N (>100K) | UMAP (scalable) |
| Probabilistic model | PCA (Gaussian assumption) |
| Non-linear manifold, scalable | UMAP |

---

## Metric Suitability Matrix

| Metric | PCA | t-SNE | UMAP |
|--------|-----|-------|------|
| Variance explained | ✓ | – | – |
| Reconstruction error | ✓ | – | – |
| Trustworthiness/Continuity | ✓ | ✓ | ✓ |
| Downstream task accuracy | ✓ | ✓ | ✓ |
| Visual cluster separation | ~ | ✓ | ✓ |
| Preserves global structure | ✓ | poor | good |
| Scalability | O(min(n,d)²) | O(n²) | O(n log n) |

---

**Caution**: t-SNE/UMAP are **not** for general dimensionality reduction for downstream ML (they distort distances). Use for visualization or as preprocessing for clustering only. For feature extraction, prefer PCA or encoders.
