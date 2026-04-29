# t-SNE — ASCII Diagrams & Visual Concepts

---

## 1. Pairwise Affinities: High‑d (Gaussian) vs Low‑d (Student‑t)

High‑d conditional affinity `p_{j|i}` (Gaussian kernel around i):

```
          σ_i (adaptive)
        <------->
   ...--+-------+--...   x_j
        |    *  |
        |    |  |
p_{j|i} |    |  |
        |    |  |
   ...--+----i--+--...   x_i (center)

     ^           ^
     |           |
  close       farther
 neighbors   (small p)
```

Symmetrized joint `p_{ij}` combines both directions.

Low‑d similarity `q_{ij}` (Student‑t, 1 df):

```
q_{ij} ∝ 1 / (1 + ||y_i - y_j||^2)

          y_j
           *
          /|
         / |
      t  /  |
      a  |   |
      i  |   |   heavy tails allow moderate distances
      r  |   |   to retain non‑tiny q_{ij} for mid‑range pairs
get(q) |   |   |
      \  |   /
       \ |  /
        \| /
         * y_i
```

Effect: heavy tails → `q_{ij}` decays slower than Gaussian, reducing crowding.

---

## 2. t-SNE 2D Map with Clusters

```
        *   *       *       *
      *     |         \     *
     *      |          *    *
*---*-------+-----------+----*---*
     *      |           \    *
      *     |            \   *
       *    *       *     *    *
          *   *         *   *

Legend:
  *       : data points
  clusters: tight groups of same‑label points
  lines   : neighborhood relationships (implicit by proximity)

Properties:
- Local points stay close.
- Separate clusters often form gaps (exaggeration helps).
- Cluster sizes and inter‑cluster distances not to scale.
```

---

## 3. Effect of Perplexity

Small perplexity (local focus):

```
*   *       *   *           *   *
  *   *   *   *               *   *
    *   *       *   *   *       *

=> many small fragments; each point sees few neighbors
=> high‑d neighbors preserved only very locally
```

Large perplexity (global smoothing):

```
          ********************
        **                    **
       *                        *
      *                          *
      *                          *
       *                        *
        **                    **
          ********************

=> neighborhoods become global; distinct clusters merge
=> local detail washed out
```

Interpretation: choose perplexity to match expected neighborhood scale.

---

## 4. Effect of Early Exaggeration

Without exaggeration (or small factor):

```
* * * * * * * * * * * * * * * * * *
 * * * * * * * * * * * * * * * * *
  clusters overlap, gaps unclear
```

With exaggeration (multiply `p_{ij}`):

```
*   *   *       *       *       *   *   *
    *   *   *       *       *   *   *
      *   *   *   *       *   *   *   *
=> attractive forces increased → tighter clusters,
   larger inter‑cluster gaps, clearer separation.
```

---

## 5. Learning Rate Impact

Too low (η too small):

```
*   *
  *   *
    *   *
      *   *   (slow to spread)
=> points barely move; map remains crumpled
```

Too high (η too large):

```
*                                         *
  *                                     *
    *                                 *
      *                             *
        *                         *    (exploding layout)
=> instability, oscillations, possible divergence
```

Good η (stable):

```
*    *    *        *        *    *    *
   *    *    *    *    *    *    *
      *    *    *        *    *    *
=> smooth convergence to a readable map
```

---

## 6. t-SNE vs PCA Comparison (2D)

PCA (linear projection):

```
      *
       *
        *  *
          *   *
            *    *
              *     *
                 *      *

=> maximizes variance along axes; preserves global linear structure
=> clusters can overlap heavily if non‑linear
```

t‑SNE (nonlinear, local):

```
      *   *       *       *
          *   *       *   *
    *   *           *       *
        *       *       *
=> separates clusters, distorts global geometry,
   preserves local neighborhoods
```

---

## 7. Motion of Points Across Iterations

Early iterations (exaggeration):

```
1) Random init (overlapping):
   **  * **  * *  **  **

2) Forces open clusters, push apart:
   *     *      *        *

3) Refine local neighborhoods:
   *   *   *  *    *    * *

4) Converged:
   * *   *     *      *   *
    *       *      *    *
```

Points drift from random positions, open up into clusters, then locally rearrange.

---

## 8. Cluster Emergence Visualization

Time →

```
t=0   t=50   t=150   t=250   t=500
**     **    *  *    *   *    *   *
**  →  * * → *   * → * *  →  * *  → ...
**     * *    *  *    *   *    *   *
```

Clusters "emerge" from noise as attractive forces align with `p_{ij}`.

---

## 9. Crowding Problem: Heavy Tails Solution

Crowding problem (Gaussian Q in 2D):

High‑d: many moderately distant pairs → map tries to place them all at moderate low‑d distances → only limited room in 2D → many points collapse near mid‑range distances ("crowding").

Solution — Student‑t Q (heavy tails):

```
Gaussian Q decays fast:
   q_g ∝ exp(-||y||^2)

Student-t Q decays polynomially:
   q_t ∝ (1 + ||y||^2)^{-1}

Result: moderate high‑d distances can be represented by larger
low‑d distances without forcing q near zero → less crowding,
better separation of neighborhoods.
```

Diagram (tail weight):

```
Gaussian:      ****
               *  *
               *  *   <-- thin tails
               *  *
                ***

Student‑t:      *      *
              *   *   *   *
            *       *       *
           *           *           *   <-- heavy tails
          *               *
```

---
