# ASCII_DIAGRAMS.md — UMAP Visual Explanations

## Overview
ASCII diagrams illustrating UMAP’s manifold construction, simplicial sets, hyperparameter effects, and optimization process. Designed to complement algorithmic understanding with intuitive visual representations.

---

## 1. Manifold with Local Fuzzy Sets
```
High-D Space (ambient)
--

   *       *          *               Points distributed in high-D
    \     / \         |                
     \   /   \        |               Fuzzy neighborhood of point A:
      \_A_\_/         |               Each point has a local metric ball
       /|   \ \       |               with adaptive radius σ_i.
      / |    \  \      |
     *  |     \   \   *
        |      \   \/
        |       \_\_\_\_\_\_             Local connectivity encoded as
                  fuzzy set            weighted graph edges.

Legend:
  *  = Data point
  A  = Focal point
  \_ = Fuzzy connection (weight ∈ [0,1])
```

---

## 2. High-D vs Low-D Fuzzy Simplicial Sets
```
HIGH-DIMENSIONAL FUZZY SIMPLICIAL SET         LOW-DIMENSIONAL FUZZAL SIMPLICIAL SET
(From data)                                   (Embedding)
                                              
      A                                          α (A)
     /|\                                        /|\
    / | \                                      / | \
   B--C--D         Fuzzy weights X_ij         β--γ--δ
   |\ | /|        (dense, heavy-tailed)       |\ | /|
   | \|/ |        ≈ geodesic distances        | \|/ |
   |  E  |                                   |  ε  |
   | /|\ |                                   | /|\ |
   |/ | \|         ||X - Y||_CE → min        |/ | \|
   F--G--H         (cross-entropy)            F--G--H
                                              
Top: Original fuzzy graph in high-D.       Bottom: Optimized fuzzy graph in low-D.
Edges weighted by X_ij (high-d) and Y_ij (low-d).   Goal: Match top to bottom via CE loss.

Key:
  Vertices = Points {A..H}
  Edges    = Fuzzy adjacencies (weight = certainty)
  CE       = Cross-entropy between X and Y fuzzy sets
```

---

## 3. Effect of n_neighbors (Local vs. Global)
```
SMALL n_neighbors (e.g., 5)                LARGE n_neighbors (e.g., 100)
(Local emphasis)                            (Global emphasis)
                                            
   Cluster A      Cluster B                    ______________
  +-------+      +-------+                   /                \
  | *   * |      | *   * |                  /                  \
  |  \ /  |      |  \ /  |                 /      Cluster A     \
  |   *   |      |   *   |                /       +-------+       \
  |  / \  |      |  / \  |      vs       /        | *   * |        \
  +-------+      +-------+               /         |  \ /  |         \
                                        /          |   *   |          \
  Cluster C      Cluster D             / Cluster C |  / \  | Cluster D \
  +-------+      +-------+            / +-------+ | /     \ | +-------+ \
  | *   * |      | *   * |           | | *   * | |/       \| | *   * | |
  |  \ /  |      |  \ /  |           | |  \ /  | |         | |  \ /  | |
  |   *   |      |   *   |           | |   *   | |         | |   *   | |
  |  / \  |      |  / \  |           | |  / \  | |         | |  / \  | |
  +-------+      +-------+           | +-------+ |         | +-------+ |
                                    /  +-----------+         +-----------+
                                   /

Small n_neighbors:                        Large n_neighbors:
- Preserves fine local neighborhoods      - Captures global manifold topology
- Clusters appear distinct                - Clusters may merge or align globally
- Sensitive to noise                      - Smofter, more continuous layout
- Better local trustworthiness            - Better global continuity, MRRE
```

---

## 4. Effect of min_dist (Cluster Tightness vs Separation)
```
MIN_DIST = 0.01 (Very small)                MIN_DIST = 0.3 (Medium)                MIN_DIST = 0.8 (Large)
(Tight clusters)                            (Balanced)                             (Well-separated)
                                           
  +------------+                            +------------+                          +------------+
  |*  *     *  |                            |*   *    *  |                          |*      *     |
  |  *   *     |                            |    * *  *  |                          |      *      |
  |    * *     |                            |   *    *   |                          |   *         |
  |     *  *   |                            | *      *   |                          |             |
  |*     *  *  |                            |*         * |                          |     *       |
  |          * |                            |            |                          |  *   * *    |
  +------------+                            +------------+                          +-------------+
                                                                                     |
  Clusters overlap slightly;          Good separation with natural gaps;             Excessive gaps;  
  dense, cohesive appearance.         clusters visually distinct.                     cluster shapes
  May obscure density differences.                                               exaggerated; artificial gaps.

Trade-off: Tight clusters improve visual cohesion but may hide structure; large min_dist improves
separation but may create misleading gaps and fragment true clusters.
```

---

## 5. UMAP 2D Map Clusters Example
```
Typical UMAP 2D Embedding (multi-cluster dataset)
--

        ^ Component 2
        |
   C3   |          C1
        |      +-------+
        |      | +---+ |
        |      | | * | |
        |      | +---+ |
        |  +---+-------+---+
        |  | +---+     |   |
        |  | | * |     |   |
        |  | +---+  C2 |   |
        |  +-----------+   |           C4
        |      |       |   |            +--+
        |  C5  |       |   |           /    \
        | +--+ |       |   |          /+----+\
        | |*| |       |   |         / | *  | \
        +-+--+-+       |   |        |  +--+  |
          |    |       |   |        |      |  |
          +----+       |   |        +------+  |
                C6    |   |               \  /
                      |   |                \/+
                      +---+-------------------
                          |                C7
                          +----------------
                                  Component 1 -->

Clusters (C1–C7) emerge as connected components with high internal weight density.
Local neighborhoods preserved; global layout reflects manifold connectivity.
```

---

## 6. UMAP vs. t-SNE Comparison (Global Structure)
```
UMAP (Global Structure Preserved)         t-SNE (Local Structure Emphasis)
                                          
   +-------------+    +--+                   +-------------+    +--+
   | *    * *    |    |  |                   | *    * *    |    |  |
   |  * *   *    |    |B |                   |  * *   *    |    |  |
   |   *    *    |    |  |                   |   *    *    |    +--+
   +------------+ +--+  +--+                 +-------------
   | *      *    | |A |                                       A and B may be placed
   |  *  * *     | +--+   vs                                    far apart even if they
   |   *   *     |                                          share same global structure.
   |    *    *   |
   +-----------+ |
   +-----------+ |
   | *  *  *   | |
   |   *   *   | |
   |    *  *   | |  UMAP keeps A and B aligned in global layout
   |     **    | |  when they belong to same manifold region.
   +-----------+ |
   +-----------+ |
   | *  * * *  | |
   |   **   *  | |  UMAP often reveals broader trends.
   |  *      * |
   +-----------+

UMAP: Maintains continuity across manifold; t-SNE: May fragment global structure.
```

---

## 7. Cross-Entropy Loss Surface Sketch
```
Cross-Entropy Loss L(θ) during optimization (θ = embedding coordinates)

  L
  ^                                                         (Initial random)
  |                                                         High CE (mismatch)
  |   *
  |     *                                                 /
  |       *                                               /
  |         *                                             /
  |           *                                           /
  |             *                                         /
  |               *                                       /
  |                 *                                     /       Local minima
  |                   *     _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ /¯¯¯¯¯¯ (convergence)
  |                     *   /  _ _ _ _ _            _ /
  |                       * /  _ _ _ _ _ _ _ _ _ _/  _
  |                         |/    _ _ _ _ _ _ _ _ _/  _ _
  +------------------------------------------------------> Optimization step
    random      early      mid       late      converged
    init        steps      steps     steps     (low CE)

Interpretation:
- High CE initially: random embedding mismatches high-d fuzzy set.
- Rapid descent: attractive/repulsive forces rearrange points.
- Plateau: embedding aligns with manifold; small oscillations around optimum.
- Multiple runs may converge to different local minima (random_state matters).
```

---

## 8. UMAP Graph Construction (kNN + Fuzzy)
```
Step 1: kNN Graph (Undirected, approximate)
        
        *-----*-----*-----*       k=10 (example)
        |\   /|\   /|\   /|       Each point connects to ~k nearest neighbors.
        | *-*-*-*-*-* * | |
        |/|/|/|/|/|/|/|/|/|       Edges weighted by adaptive Gaussian kernel.
        *-*-*-*-*-*-*-*-*-*       
        |\|/|\|/|\|/|\|/|/|
        | *-*-*-*-*-*-*-*-*
        |/|/|/|/|/|/|/|/|/|       Sparse approximate nearest neighbors (ANN via
        *-*-*-*-*-*-*-*-*-*       NMSLIB/FAISS/HNSW) enable O(N log N) scaling.

Step 2: Local Metric Normalization (ρ, σ)
        For each point i:
          ρ_i = ||x_i - nearest(x_i)||   (self-loop distance)
          σ_i chosen s.t. Σ_j exp(-(||x_i-x_j|| - ρ_i)/σ_i) = log₂(k)

Step 3: Fuzzy Set Membership
        w_ij = exp(-(||x_i-x_j|| - ρ_i - ρ_j)/σ_i)   [asymmetric]
        W_ij = w_ij + w_ji - w_ij*w_ji               [symmetric fuzzy union]

Result: Weighted graph representing high-d fuzzy simplicial set.
```

---

## 9. Optimization Process Convergence
```
Optimization Phases (SGD on embedding coordinates):

Phase A (Initialization) — Spectral layout or random
        Points spread roughly according to Laplacian eigenvectors.
        Provides good global initialization vs. random t-SNE init.

Phase B (Force Application) — Negative sampling style
        For each edge (i,j) with weight W_ij (high-d):
          attractive_force  ∝ W_ij * ||y_i - y_j||      (if Y too spread)
        For negative samples (i,k) with low W_ik:
          repulsive_force   ∝ (1 - W_ik) / (1 + ||y_i - y_k||²)  (push apart)
        Combined update:
          Δy_i = η [ Σ_{j∈N(i)} attractive + Σ_{k∉N(i)} repulsive ]

Phase C (Negative Sampling / Repulsion) — Efficient approximation
        Instead of all-pairs repulsion, sample negatives per point.
        Keeps complexity O(N) per epoch.

Phase D (Smoothing) — Learning rate decay
        η(t) = η₀ / (1 + α t)
        Early: large steps for coarse layout.
        Late: small steps for fine adjustment.

Convergence Signs:
  - Loss (CE) stabilizes with small oscillations.
  - k-neighbor preservation (trustworthiness) plateaus.
  - Visual layout no longer changes qualitatively.
  - Gradient norms diminish below threshold.

Typical schedule: 200–500 epochs, early exaggeration (1.0–12.0x weights) for first ~50 epochs
helps form tight clusters, removed later to refine global layout.
```

---

*Date: 2026-04-24*
*Document: ASCII_DIAGRAMS.md — UMAP Visual Guide*