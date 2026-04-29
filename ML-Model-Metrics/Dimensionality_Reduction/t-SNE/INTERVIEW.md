# t-SNE — Interview Questions (Junior → Staff)

---

## 1. Intuition & Objectives

**Q1: What does t‑SNE try to preserve when mapping high‑dimensional data to 2D/3D?**
- Preserves **local neighborhoods**: nearby points in high‑d remain nearby in low‑d.

**Q2: Why is it called “t‑distributed” Stochastic Neighbor Embedding?**
- The low‑d similarity distribution uses a **Student‑t distribution with 1 degree of freedom** (heavy tails) to compute pairwise similarities, while the high‑d similarities use Gaussians.

**Q3: What is the optimization objective?**
- Minimize the **Kullback‑Leibler divergence** `KL(P || Q)` between the joint distribution P (high‑d) and Q (low‑d).

**Q4: Why use a heavy‑tailed t‑distribution in low‑d instead of a Gaussian?**
- Heavy tails alleviate the **crowding problem**: moderate high‑d distances can be represented by larger low‑d distances without forcing `q_{ij}` to near‑zero, preserving local neighborhoods and separating clusters.

---

## 2. Perplexity

**Q5: What does perplexity mean in t‑SNE?**
- Perplexity is a smooth measure of the effective number of neighbors. It is defined as `2^{H(P_i)}` where `H` is Shannon entropy of the conditional distribution `p_{j|i}`. The bandwidth `σ_i` is chosen (by binary search) so each point has that effective number of neighbors.

**Q6: How do you pick perplexity? Give a rule of thumb.**
- Typical values: **5–50** or roughly `N/100` (but not larger than the dataset). Smaller perplexity emphasizes very local structure; larger perplexity captures broader neighborhoods.

**Q7: What happens if perplexity is too small or too large?**
- Too small: fragmented map with many tiny clusters; only very local neighbors preserved.
- Too large: clusters merge; local detail washes out; map resembles a global blob.

---

## 3. Distributions & KL Divergence

**Q8: Why KL divergence `KL(P || Q)` and not symmetric divergence or MSE?**
- KL measures how much information is lost when Q is used to approximate P. Minimizing `KL(P || Q)` forces low‑d similarities Q to match high‑d similarities P (asymmetrically), which emphasizes preserving high‑d probabilities for pairs with non‑negligible `p_{ij}`.

**Q9: What is the form of `p_{ij}` and `q_{ij}`?**
- `p_{ij} = (p_{j|i} + p_{i|j}) / (2N)`, where `p_{j|i}` is Gaussian‑based conditional probability.
- `q_{ij} = (1 + ||y_i − y_j||^2)^{-1} / Σ_{k≠l} (1 + ||y_k − y_l||^2)^{-1}` (Student‑t based).

**Q10: What is the gradient of the t‑SNE cost (without exaggeration)?**
- `∂C/∂y_i = 4 Σ_j (p_{ij} − q_{ij}) (y_i − y_j) (1 + ||y_i − y_j||^2)^{-1}`.

---

## 4. Barnes‑Hut & Scalability

**Q11: What is Barnes‑Hut t‑SNE and why is it needed?**
- Barnes‑Hut is an **approximation using a quadtree (2D)/octree (3D)** to compute gradient forces in `O(N log N)` instead of `O(N²)`. It aggregates distant groups of points into pseudo‑points when their angular size is small, trading accuracy for speed/memory.

**Q12: What is FIt‑SNE?**
- FIt‑SNE uses **grid‑based interpolation + FFT** to accelerate force calculations for very large N, often with GPU support.

---

## 5. Early Exaggeration & Learning Rate

**Q13: What is early exaggeration and what effect does it have?**
- Early exaggeration multiplies `p_{ij}` by a constant (often 12) for the first ~250 iterations. It increases attractive forces, leading to tighter clusters and clearer separation in the final map.

**Q14: How does the learning rate affect t‑SNE results?**
- Too low: slow convergence, cramped layout.
- Too high: unstable map, points diverge, KL oscillates or increases.
- Default often `200` (Barnes–Hut). Interaction with initialization: PCA initialization improves stability at higher rates.

**Q15: Typical iteration schedule?**
- Early exaggeration for ~250 iterations, then standard optimization for 250–1000 iterations until convergence.

---

## 6. Initialization & Randomness

**Q16: Why is PCA initialization recommended?**
- PCA init spreads points in a low‑d linear projection, which tends to avoid bad local minima and leads to more stable, reproducible layouts compared to pure random initialization.

**Q17: Is t‑SNE deterministic?**
- No. Random initialization and stochastic optimization make results vary across runs. Fix random seed for reproducibility; run multiple seeds to assess robustness.

---

## 7. Out‑of‑Sample & Embedding New Points

**Q18: Can vanilla t‑SNE embed new points without retraining?**
- No. Classic t‑SNE does not provide an explicit mapping `x → y`. Options: retrain with added points, use parametric (neural) t‑SNE, or approximate via interpolation/nearest neighbors.

**Q19: What is parametric t‑SNE?**
- A neural network `f_θ` is trained to map high‑d inputs to low‑d embeddings by minimizing the t‑SNE loss. Once trained, `f_θ` can embed new points.

---

## 8. Metric Choices & Preprocessing

**Q20: Should you scale features before t‑SNE (Euclidean)?**
- Yes. Feature scaling (zero mean, unit variance) is important because Euclidean distances are sensitive to feature scales.

**Q21: When would you use precomputed distances in t‑SNE?**
- For domain‑specific metrics (cosine, DTW, graph distances) or when inputs are not vectorial (e.g., time series, graphs) but pairwise distances can be computed.

**Q22: Why is PCA pre‑processing strongly recommended?**
- It reduces noise, mitigates curse of dimensionality for distance computations, speeds up the algorithm, and improves stability when using PCA initialization.

---

## 9. Evaluation Metrics

**Q23: What are trustworthiness and continuity?**
- Trustworthiness: fraction of low‑d nearest neighbors that were neighbors in high‑d (penalizes local intruders).
- Continuity: fraction of high‑d neighbors preserved locally in low‑d (penalizes holes).
- Both depend on chosen K (number of neighbors).

**Q24: Is lower KL divergence always better?**
- Not necessarily. KL can overfit to noise, and low KL does not guarantee better interpretability or global structure. Use trustworthiness/continuity or downstream task performance for evaluation.

**Q25: When might you measure classification accuracy after projection?**
- To assess whether label‑relevant structure is preserved (e.g., train k‑NN on embedding and test on held‑out labels).

---

## 10. Comparisons (t‑SNE vs PCA vs UMAP)

**Q26: t‑SNE vs PCA — when would you choose each?**
- PCA: linear global structure, fast, deterministic, good for preprocessing/variance retention and downstream linear models.
- t‑SNE: nonlinear, local‑focused, exploratory visualization where preserving neighborhoods matters more than global distances.
- Choose PCA for feature reduction and global linear patterns; choose t‑SNE to visualize local clusters.

**Q27: t‑SNE vs UMAP — key differences?**
- UMAP often preserves more global structure and scales well, supports out‑of‑sample extension, and can be faster. t‑SNE emphasizes local neighborhoods and has a clearer probabilistic interpretation (KL objective). Empirical choice depends on dataset and goals.

**Q28: Should you use t‑SNE to count clusters or compare cluster sizes?**
- No. t‑SNE distorts global geometry and cluster sizes; cluster separation in 2D should not be interpreted as quantitative distance or cardinality.

---

## 11. Limitations & Pitfalls

**Q29: What are major limitations of t‑SNE?**
- O(N²) memory for exact version.
- Non‑deterministic.
- No out‑of‑sample embedding in vanilla form.
- Local focus distorts global structure and cluster sizes.
- Sensitive to hyperparameters (perplexity, learning rate).
- Interpretation requires care (distances between clusters not meaningful).

**Q30: When should you avoid t‑SNE?**
- Need global structure or quantitative cluster distances.
- Require out‑of‑sample embeddings repeatedly.
- Dataset extremely large and approximations insufficient.
- Deterministic, comparable embeddings across runs mandatory.
- Primary goal is feature reduction for linear models (use PCA/supervised methods).

---

## Quick Reference Summary

| Concept | Key Point |
|--------|-----------|
| Objective | Minimize `KL(P || Q)` (local neighborhoods) |
| High‑d similarity | Gaussian‑based `p_{ij}` |
| Low‑d similarity | Student‑t (`q_{ij}`) — heavy tails |
| Perplexity | Effective number of neighbors; tune 5–50 |
| Early exaggeration | Multiplies `p_{ij}` early to tighten clusters |
| Learning rate | Default ≈200; adjust if unstable |
| Scaling | Scale features for Euclidean distances |
| PCA pre‑process | Strongly recommended |
| Scalability | Use Barnes‑Hut (≈N log N) or FIt‑SNE for large N |
| Deterministic? | No — fix seed; run multiple seeds |
| Out‑of‑sample | Not native — use parametric or UMAP |
| Evaluation | Trustworthiness, continuity, downstream task accuracy |
| When not to use | Need global structure, out‑of‑sample, cluster‑size interpretation |

---
