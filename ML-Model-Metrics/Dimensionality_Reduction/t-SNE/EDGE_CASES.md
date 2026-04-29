# t-SNE — Edge Cases, Practical Guidance & Pitfalls

---

## 1. Perplexity Selection (Rule of Thumb)

- Typical range: **5–50**.
- Heuristic: `min(30, N/100)` or `min(50, N/100)` — but never exceed number of points.
- **Small N** (N < 100): use lower perplexity (5–15).
- **Very large N**: perplexity beyond ~100 rarely helps and increases compute.
- Validate by scanning multiple perplexities and checking:
  - Visual cluster separation and stability.
  - Trustworthiness/continuity at chosen K.

---

## 2. Learning Rate Criticality (Default 200)

- Default `learning_rate=200` is reasonable for many datasets with `init='pca'` and Barnes–Hut.
- Symptoms:
  - **Too low**: layout is tightly packed, points do not spread, KL decreases slowly.
  - **Too high**: points explode, KL oscillates or increases, map is unstable.
- Remedies:
  - Reduce (try 10–100) if unstable.
  - Increase (try 200–2000) if convergence is very slow and layout is cramped.
  - Use learning rate schedules (reduce on plateau).
- Interaction with initialization: PCA init is more stable than random at higher rates.

---

## 3. Non‑Determinism (Random Initialization)

- Random init → different layouts across runs (point permutations, cluster rotations).
- **Reproducibility**: fix random seed (`random_state`) for stable results.
- Running multiple seeds is recommended to ensure observed structure is not an artifact.
- Metric variability: trustworthiness/continuity can vary; report mean/std over seeds.

---

## 4. No Native Out‑of‑Sample Embedding

- Classic t‑SNE cannot embed new points without retraining on full dataset.
- Options:
  - Retrain with concatenated data (expensive).
  - Use parametric t‑SNE (neural network that learns a mapping `f_θ(x) → y`). Train `θ` by minimizing the t‑SNE loss, then apply `f_θ` to new points.
  - Approximate via interpolation into existing embedding (e.g., kernel regression or nearest‑neighbor mapping) — less principled.
- If out‑of‑sample is required, consider UMAP (supports transform) or train a parametric model.

---

## 5. Metric Choice: Euclidean vs Precomputed

- Euclidean (default):
  - Sensitive to feature scaling — always **scale features** (zero mean, unit variance) before computing distances.
  - Works well for dense, continuous features.
- Precomputed distances:
  - Enables use of domain‑specific metrics (cosine, DTW, graph distances).
  - Must be symmetric and non‑negative.
  - Beware: metric choice changes neighborhood graphs and resulting 2D maps profoundly.
- Sparse high‑d data: consider cosine or other metrics less sensitive to zeros.

---

## 6. Scalability & Memory (O(N²) Problem)

- Exact t‑SNE: pairwise affinities require **O(N²)** memory — infeasible for N > ~10k.
- Approximations:
  - **Barnes‑Hut t‑SNE**: O(N log N) time/space; uses quadtree/octree; default in many libraries; good for N up to ~100k.
  - **FFT‑Interpolated t‑SNE** (e.g., FIt‑SNE): faster for very large N via interpolation on a grid; requires CUDA for best performance.
  - **Multicore/approximate nearest neighbors**: limit neighbors per point (e.g., perplexity‑based neighborhood) to reduce memory.
- Practical: if N huge, preprocess (PCA to 50–100 dims), then Barnes‑Hut t‑SNE.

---

## 7. Cluster Size Sensitivity (Large Clusters Dominate)

- KL objective is averaged over pairs; large dense clusters exert strong attractive forces and can dominate layout.
- Effects:
  - Small clusters may be scattered or absorbed into larger groups.
  - Inter‑cluster distances may not reflect true high‑d dissimilarities.
- Mitigations:
  - Adjust perplexity to match expected cluster scale.
  - Use class‑balanced subsampling for visualization if label imbalance is extreme.
  - Consider UMAP (often better at preserving both large and small clusters).

---

## 8. Global Structure Distortion

- t‑SNE emphasizes local neighborhoods; global distances are unreliable.
- Examples of distortion:
  - Two equally distant clusters in high‑d may appear at different distances in 2D.
  - Cluster sizes in 2D do not correspond to N or variance in high‑d.
- Remedy: do **not** interpret inter‑cluster distances as meaningful; use quantitative global metrics (e.g., trustworthiness at larger K) or complement with PCA/UMAP for global view.

---

## 9. Early Stopping Criteria

- Monitor:
  - KL divergence change (stop when ΔKL < ε over several iterations).
  - Visual stability (no major topology changes over last ~50–100 iterations).
  - Gradient norm (small gradients indicate convergence).
- Practical: run fixed schedule (250–1000 iterations) with early exaggeration for 250 iterations.
- Do not over‑fit: excessive iterations can lead to tightly coiled maps and loss of interpretability.

---

## 10. PCA Pre‑Processing (Strongly Recommended)

- Why PCA pre‑processing?
  - Removes noisy dimensions, reduces rank, and speeds up distance computations.
  - Initializes embedding with PCA (`init='pca'`) yields more stable, reproducible layouts.
  - Mitigates curse of dimensionality for distance computations (improves neighborhood quality).
- Typical: reduce to 30–100 dimensions (or variance‑threshold) before t‑SNE.
- Note: PCA pre‑processing is linear; nonlinear structure can be lost if reduced too aggressively.

---

## 11. When Not to Use t‑SNE

- You need **global structure preservation** (use PCA or UMAP).
- You must embed **new points out‑of‑sample** repeatedly (use UMAP or parametric t‑SNE).
- Dataset is **very large (N >> 100k)** and approximations are insufficient or too slow (consider UMAP or large‑scale PCA).
- You need **deterministic, comparable embeddings** across many runs/seeds without fixing seed (t‑SNE is non‑deterministic).
- You plan to interpret **cluster sizes or inter‑cluster distances** quantitatively.
- Primary goal is **feature reduction for downstream linear models** (use PCA, ICA, or supervised methods).

---

## 12. Evaluation: Trustworthiness & Continuity (K‑neighbors)

- Definitions (for chosen K, e.g., K=12):
  - **Trustworthiness**: fraction of low‑d nearest neighbors that are also high‑d neighbors. Penalizes local "intruders."
  - **Continuity**: fraction of high‑d neighbors preserved as neighbors in low‑d. Penalizes "holes" in neighborhoods.
- Compute over all points, average.
- Choice of K matters: small K emphasizes local fidelity; larger K probes broader neighborhood preservation.
- Report both metrics + random seed and perplexity.

---

## 13. Practical Checklist

- [ ] Scale features (mean 0, variance 1) if using Euclidean distances.
- [ ] PCA pre‑process to 30–100 dims (unless domain metric is essential).
- [ ] Pick perplexity (start 30), run sweeps (10, 30, 50).
- [ ] Fix random seed for reproducibility; run multiple seeds for robustness.
- [ ] Use Barnes‑Hut (or FIt‑SNE) for large N.
- [ ] Set learning_rate=200, adjust if unstable (try 10–500).
- [ ] Early exaggeration=12 for 250 iterations.
- [ ] Iterate 500–1000 steps; monitor KL and visual stability.
- [ ] Evaluate trustworthiness/continuity at K=12 (or task‑relevant K).
- [ ] Avoid interpreting inter‑cluster distances/sizes.
- [ ] If out‑of‑sample needed, train parametric t‑SNE or use UMAP.

---
