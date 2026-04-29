# t-SNE — Metrics & Evaluation

## Core Objective

Minimize the Kullback-Leibler divergence between two distributions:

- **P**: Joint probabilities (symmetrized conditional affinities) in the **high‑dimensional** space.
- **Q**: Joint probabilities derived from a **Student‑t distribution** (1‑df) in the **low‑dimensional** map.

The optimization seeks `KL(P || Q) = Σ_i Σ_j p_ij log(p_ij / q_ij)`.

---

## 1. Similarity Probabilities (High‑d)

1. Compute pairwise squared Euclidean distances `||x_i − x_j||²`.
2. For each `i`, set a Gaussian bandwidth `σ_i` by binary search to achieve a fixed **perplexity**:
   - Perplexity = `2^H(P_i)` where `H(P_i) = −Σ_j p_{j|i} log₂ p_{j|i}`.
   - Conditional affinity: `p_{j|i} = exp(−||x_i − x_j||² / (2σ_i²)) / Σ_{k≠i} exp(−||x_i − x_k||² / (2σ_i²))`.
3. Symmetrize: `p_{ij} = (p_{j|i} + p_{i|j}) / (2N)` → joint distribution over pairs.

Interpretation: `p_{ij}` is proportional to the probability that `i` and `j` are neighbors under a Gaussian kernel centered at `i` (and vice‑versa). High‑d neighborhoods are **local**; distant points have negligible affinity.

---

## 2. Low‑d Student t‑Distribution

- Low‑d similarity (unnormalized): `q_{ij} ∝ (1 + ||y_i − y_j||²)^{-1}`.
- Normalized joint distribution: `q_{ij} = (1 + ||y_i − y_j||²)^{-1} / Σ_{k≠l} (1 + ||y_k − y_l||²)^{-1}`.

**Why Student‑t (heavy tails)?**
- Heavy tails alleviate the *crowding problem*: moderate distances in high‑d would be compressed to very small distances in low‑d with a Gaussian, causing points to collapse. The 1‑df t‑distribution has heavier tails, allowing moderate-to-large low‑d distances to represent many moderately dissimilar pairs, preserving local neighborhoods while separating clusters.

---

## 3. KL Divergence Optimization

- Gradient (standard t‑SNE, no exaggeration):
  - `∂C/∂y_i = 4 Σ_j (p_{ij} − q_{ij}) (y_i − y_j) (1 + ||y_i − y_j||²)^{-1}`.
- Early exaggeration phase: multiply `p_{ij}` by factor (typically `12`) for first ~250 iterations.
  - Effect: strengthens attractive forces, inflates cluster gaps, encourages clearer separation.
  - After exaggeration, revert to true `p_{ij}`; final layout refines local structure.

**Optimization notes:**
- Use momentum (e.g., 0.5 early, 0.8 late) and adaptive learning rate (or fixed tuned rate).
- Stop when KL change is small or structure visually stable.

---

## 4. Perplexity Hyperparameter

- Controls effective number of neighbors (effective Gaussian kernel width).
- Rule of thumb: 5–50, or approximately `N / 100` (but not larger than N/3).
- **Small perplexity** → very local neighborhoods (risk of fragmentation, many tiny clusters).
- **Large perplexity** → broader neighborhoods (risk of collapsing distinct clusters, emphasizes global trends).
- Interpretation: perplexity ≈ smooth measure of the number of close neighbors each point has. Tune by inspecting 2D maps and KL convergence.

---

## 5. Early Exaggeration

- Multiplier on `p_{ij}` (typically 12) during early iterations.
- Encourages tight clusters with clear gaps.
- Too high/long exaggeration can create artificial gaps; too little can yield overlapping clusters.

---

## 6. Learning Rate (η)

- Default often `200` in classic Barnes‑Hut t‑SNE.
- **Too low**: slow convergence, points may not open up.
- **Too high**: map can become unstable, points fly apart, KL oscillates or diverges.
- Practical: try 10–2000; use adaptive schedules or reduce if diverges. Some implementations (e.g., `init='pca'`) are more stable at higher rates.

---

## 7. Number of Iterations

- Typical: 250–1000 (more for large N or complex structure).
- Early exaggeration for ~250 iterations, then standard gradient descent.
- Monitor KL: rapid early drop, then slow decay; plateau suggests diminishing returns.

---

## 8. Metric Choices (Precomputed Distance)

- t‑SNE can accept a **precomputed** pairwise distance matrix (instead of Euclidean on vectors).
- Internally: convert distances to conditional affinities via Gaussians (same σ search per row).
- Caveats:
  - Metric must satisfy non‑negativity and symmetry; triangle inequality helps but not required.
  - Choice of metric dramatically affects neighborhoods (e.g., cosine vs Euclidean vs DTW).
  - Precomputed distances bypass feature scaling concerns but require O(N²) memory unless approximated.

---

## 9. Evaluation Metrics

- **Trustworthiness (K)**: fraction of nearest neighbors in low‑d that were neighbors in high‑d (penalizes local violations). Values near 1 are good.
- **Continuity (K)**: fraction of high‑d neighbors preserved locally in low‑d. Complements trustworthiness.
- **KL divergence**: optimization objective. Lower KL does **not** imply better interpretability; it can overfit local noise.
- **Classification accuracy after projection**: train classifier on low‑d coordinates (e.g., k‑NN) and evaluate on held‑out labels. Measures preservation of label‑relevant structure.
- **Stress** (MDS‑style): `Σ (d_ij^high − d_ij^low)^2` or rank‑based stress; less commonly reported for t‑SNE.
- **Visual inspection**: cluster separation, preservation of local neighborhoods, absence of pathological artifacts (collapsing, extreme outliers).

Note: t‑SNE is primarily an **exploratory tool**; global distances are not trustworthy. Prefer trustworthiness/continuity or downstream task accuracy for quantitative evaluation.

---

## 10. Local vs Global Structure

- Prioritizes **local neighborhoods**: nearby points in high‑d remain nearby in low‑d.
- Global structure (cluster sizes, inter‑cluster distances) can be distorted.
- Heavy‑tailed Q mitigates crowding but does not guarantee accurate global geometry.
- If global structure is critical, consider UMAP (better global preservation) or PCA (linear global structure).

---

## 11. Interpolation / Summary

- **Use t‑SNE when**:
  - Goal is to visualize local neighborhoods and cluster tendencies.
  - N is moderate (≤10k) or Barnes‑Hut/FFT approximations are acceptable.
  - You do not need to embed new points out‑of‑sample (or can use parametric extensions).
- **Avoid t‑SNE when**:
  - Need stable global distances or cluster size interpretation.
  - Require deterministic, reproducible embedding across runs without fixing seed.
  - N is very large (≥100k) and approximations are insufficient.

---
