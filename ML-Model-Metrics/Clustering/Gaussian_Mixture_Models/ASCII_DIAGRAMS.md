# Gaussian Mixture Models – ASCII Diagrams

This document uses ASCII diagrams to illustrate key geometric and algorithmic aspects of Gaussian Mixture Models (GMM) and the EM algorithm.

---

## 1. GMM as Overlapping Gaussians in 2D

A 3-component GMM in two dimensions. Each ellipse represents a contour of equal probability density (e.g., 1σ) for one Gaussian component. Contours can be elliptical, oriented, and differently sized.

```
       ^ y
       |
       |        /\\       Component 1 (μ₁, Σ₁)
       |       /  \\       /\\
       |      /    \\     /  \\      Contours: equal-density
       |     /______\\   /    \\    ellipses
       |           \\   /      \\  (e.g., 1σ)
       |            \\ /        \\
       |        . .   +   . .    \       Component 2 (μ₂, Σ₂)
       |       .         |         \     /\\
       |      .          |          \   /  \\   /
       |     .           |           \\ /    \\ /
       |    .            |            X      \\/
       |   .             |          / | \     |
       |  .              |         /  |  \\    | σ₂ (major axis)
       | .               |        /   |   \\   |
       |.                |       /    |    \\  v
       +-----------------------------------------------> x
      /|               /|       /     |     \\   \
     / |              / |      /      |      \\   \
    /  |             /  |     /       |       \\   \
   /   |            /   |    /        |        \\   \
  /    |           /    |   /         |         \\   \
 /     |          /     |  /          |          \\   \
/      |         /      | /           |           \\   \
       |    . . /       |/            |            \\   
       |   .   /        +             |             \\  Component 3 (μ₃, Σ₃)
       |  .   /        /|\           / \           / \\ /
       | .   /        / | \         /   \         /   \\/
       |.   /        /  |  \       /     \       /     X
       |   /        /   |   \     /       \     /     /|\\
       |  /        /    |    \   /         \   /     / | \\
       | /        /     |     \\ /           \\ /     /  |  \\
       |/        /      |      X (μ₂)       \     /   |   \\
       |        /       |      /|\\          \\   /    |    \\
       |       /        |     / | \\          \\ /     |     \\
       v      /         v    /  |  \\          X      |      \\ (covariance ellipses)
```

Legend:
- `X` = component mean (μ)
- Ellipses = constant-density contours (1 standard deviation)
- Overlap regions = ambiguous assignments; responsibilities shared between components
- Orientation/elongation = eigenvectors of Σ; lengths = eigenvalues (variances)

---

## 2. EM Iterations: Responsibility Shading

Illustration of a 2-component GMM over three EM iterations. Points are shaded by responsibility to component 1 (dark = high responsibility to component 1, light = high responsibility to component 2). Ellipses show 1σ contours.

### Initialization (Random)
Means placed arbitrarily; covariances initialized spherical.

```
Iter 0: Random init
       o (μ₁)                 o (μ₂)
      /|\\                    /|\\
     / | \\                  / | \\  
    /  |  \\                /  |  \
   /   |   \\              /   |   \\ 
--[-----+-----+-----+-----+-----+-----]--
  a     b     c     d     e     f     g
Shades: all points 0.5/0.5 (equal responsibility)
```

### After E-step 1
Responsibilities computed given current parameters. Points closer to a mean get higher responsibility.

```
Iter 1: E-step
       o                      o
      /|\\                    /|\\
 ████/ | ████                / | \
████/  | ████              /  |  \
███/   | ███              /   |   \
--[-----+-----+-----+-----+-----+-----]--
  a     b     c     d     e     f     g
Shading: left points → dark (near μ₁); right → light (near μ₂)
c,d = mixed responsibility (overlap region)
```

### After M-step 1 (and E-step 2)
Means shift toward weighted centroids; covariances expand/rotate to cover assigned points; responsibilities sharpen.

```
Iter 2: M-step → E-step
       o                      o
      /|\\                    /|\\
 ████/ | ██████            ███/ | \
████/  | ████████        ████/  |  \
███/   | ████████        ███/   |   \
--[-----+-----+-----+-----+-----+-----]--
  a     b     c     d     e     f     g
Shading: responsibilities more confident (c slightly mixed)
Means pulled slightly right (μ₁) and left (μ₂)
Covariances elongated along data spread
```

### Convergence (Iter 5+)
Responsibilities stabilize; ellipses tightly fit each cluster.

```
Iter 5 (converged)
       o                      o
      /|\\                    /|\\
 █████/ | ██████          ████/ | \
██████/  | ████████      ████/  |  \
█████/   | ████████      ███/   |   \
--[-----+-----+-----+-----+-----+-----]--
  a     b     c     d     e     f     g
Shading: near 0 or 1 (hard-like) except at overlap boundary (c,d)
```

Key observations:
- Responsibilities are "soft": points in overlap (c,d) retain fractional membership.
- Means shift toward probability-weighted centers, not geometric centers.
- Covariances capture spread and correlation; they are not forced spherical.

---

## 3. Log-Likelihood Surface

Log-likelihood \(\mathcal{L}(\theta)\) vs. EM iterations. EM monotonically increases likelihood, typically rapidly at first then tapering.

```
Log-likelihood
  ^
  |                                                                  ***
  |                                                               ***   ***
  |                                                            **        **
  |                                                         **              **
  |            **                                          **                  **
  |         **     **                                   **                      **
  |       **           **                             **                          **
  |    **                 **                       **                              **
  | ***                       **                 **                                  **
  |                               **             **                                      **
  |                                  **         **                                          **
  |                                     \**   **                                              **
  |                                       \***                                                  **
  +------------------------------------------------------------------------------------------> Iteration
    0    1    2    3    4    5    6    7    8    9   10   11   12   13   14   15   

Features:
- Rapid ascent early (large parameter improvements)
- Diminishing returns; plateaus near convergence
- Flat region = convergence reached within tolerance
```

---

## 4. BIC vs. AIC Curves for Selecting K

Illustrative plot of BIC and AIC against number of components \(K\). A true data-generating process with \(K=3\) is assumed. The model is fit for \(K=1,\dots,8\).

```
Criterion
  ^
  |                                                                    BIC
  |                              BIC minimum at K=3                ********
  |                                                         ****        ****
  |                                                    *****                ****
  |                                                 ***                          ****
  |                                              **                                  ****
  |                                           **                                      ****
  |                                        **                                           ****
  |                                     **                                                  ****
  |                                  ***                                                        ****
  |                               ***                                                               ****
  +-------------------------------------------------------------------------------------------> AIC
  |                           ***                                                                    ****
  |                        ***                                                                         ****
  |                     ***                                                                             ****
  |                  **                                                                                   ****
  |               **                                                                                      ****
  |            **                                                                                          ****
  |         **                                                                                             ****
  |      **                                                                                                ****
  |   ***                                                                                                   ****
  | ***                                                                                                      ****
  +----------------------------------------------------------------------------------------------------------> K (number of components)
    1    2    3    4    5    6    7    8

Notes:
- BIC has a stronger penalty; minimum often at smaller K (parsimonious).
- AIC penalizes less; may favor larger K with slightly better fit.
- True K=3 is recovered by BIC in this example; AIC might choose K=4 or K=5.
- Always inspect likelihood and clustering quality, not just criteria.
```

---

## 5. Covariance Type Demonstrations (2D Contours)

Different covariance structures produce different ellipse shapes. All examples show a single Gaussian centered at the origin for clarity.

### Full Covariance (arbitrary orientation & scale)
Eigenvectors define arbitrary axes; eigenvalues define spread along each axis.

```
Full Σ (general):
       ^
       |           \\       //
       |            \\     //
       |             \\   //
       |              \\ //
       |               X
       |              // \\
       |             //   \\
       |            //     \\
       |           //       \\
       +----------------------------> 
```

### Diagonal Covariance (axis-aligned)
No correlation; axes parallel to coordinate axes. Variances may differ per axis.

```
Diagonal Σ:
       ^
       |        | | |       
       |        | | |       
     --+--------+X+--------+--> 
       |        | | |       
       |        | | |       
       |        | | |       
```
(ellipse aligned with x/y axes; possibly stretched differently on each axis)

### Spherical Covariance (isotropic)
Equal variance in all directions; circular contours. Special case of diagonal with equal variances.

```
Spherical Σ (σ²I):
       ^
       |           o
       |         o   o
       |        o     o
       |        o  X  o
       |        o     o
       |         o   o
       |           o 
       +----------------------------> 
```

### Tied Covariance (shared across components)
Multiple components share the same Σ; ellipses for all components have same shape/orientation but different centers.

```
Two components with tied Σ:
       ^
       |          o           o
       |        o | \       / | o
       |      o   |   \   /   |   o
       |     o    |    \ /    |    o
       |    o     |     X     |     o
       |     o    |    / \    |    o
       |      o   |   /   \   |   o
       |        o | /       \ | o
       |          o           o
       +----------------------------> 
All ellipses have identical orientation & eccentricity
(shape is tied); only centers differ.
```

---

## 6. Soft Cluster Assignments: Probability Contours

For a 2-component GMM, show lines of constant responsibility for component 1. The decision boundary (responsibility = 0.5) is not necessarily a straight line.

```
Responsibility for component 1: γ(z₁)
  ^
  |            \\    0.9    //
  |             \\         //
  |              \\       //
  |         0.7    \\     //    0.7
  |                \\   //
  |                 \\ //
  |         0.5       X      0.5
  |                 // \\
  |                //   \\
  |         0.3   //     \\   0.3
  |              //       \\
  |             //         \\
  |            //    0.1    \\
  |           +------------------------> 
            μ₁                     μ₂

- Region near μ₁: γ(z₁) close to 1.0 (dark)
- Region near μ₂: γ(z₁) close to 0.0 (light)
- Curved boundary at γ=0.5 (equal probability)
- Contours are smooth; unlike K-means Voronoi (polygonal)
```

---

## 7. Comparison: GMM (Soft) vs. K-means (Hard)

### K-means Voronoi Partition (Hard Assignments)
Each point belongs entirely to the nearest centroid. Decision boundaries are straight lines (perpendicular bisectors).

```
K-means (K=2):
  ^
  |   C1: + + + + + + +                C2: o o o o o
  |        + + + + + + + + +            o o o o o o
  |          + + + + + + + + + +        o o o o o o
  |            + + + + + + + + + + +    o o o o o o o
  |              + + + + + + + + + + +  o o o o o o o
  |------------------------------------|--------------->
  |                |  decision boundary (straight)
  |                v
  +-----------------------------------------------> 
```

### GMM Soft Assignments
Probabilistic membership; overlap region with fractional assignments. Boundaries are curved (quadratic in general for equal covariance, more complex otherwise).

```
GMM (soft, K=2):
  ^
  |   C1: ███ ███ ███                 C2: ░░░ ░░░
  |        ███ ███ ███ ███             ░░░ ░░░ ░░
  |          ███ ███ ███ ███ + +       ░░░ ░░░ ░░
  |            ███ ███ ███ ███ + + + + ░░░ ░░ ░░
  |              ███ ███ ███ ███ + + + + ░░ ░░ ░░
  |------------------------------------|----------> 
  |                |~~| curved, probabilistic boundary
  |                +-- overlap (responsibility ≈ 0.5)
  +-----------------------------------------------> 
Shading: █ = high prob to C1; ░ = high prob to C2; + = points
```

Key differences:
- **K-means**: minimizes sum-of-squares; hard assignments; spherical clusters of equal variance (unless modified).
- **GMM**: maximizes likelihood; soft assignments; elliptical clusters with arbitrary covariance; provides uncertainty estimates.

---

## 8. Responsibility Matrix Visualization

For a dataset of \(N\) points and \(K\) components, the responsibility matrix \(\Gamma \in [0,1]^{N \times K}\) with \(\gamma_{nk}\) can be visualized as a heatmap. Rows = points; columns = components; color = responsibility.

```
Responsibility Heatmap (K=4, N=20)

Component:  1    2    3    4
Point
  1      ████                     (mostly C1)
  2      ████                      
  3      ████                      
  4      ████                      
  5      ████                     
  6      ████                     
  7      ████                     
  8      ████                     
  9      █████                   
 10      █████                    
 11            ██████            (mostly C2)
 12            ████████          
 13            █████████         
 14            █████████         
 15            █████████         
 16            ██████████        
 17            ███████████       
 18                      ██████  (mostly C3? typo fix: C3)
 19                      ██████  
 20                      ██████  

Legend: █ = high (close to 1); ░ = low (close to 0)
Rows sorted by MAP assignment for clarity.
```

In practice, sorting points by MAP assignment produces block-diagonal-like structure with some off-block entries representing ambiguous points (overlap regions). This visualization is useful to diagnose:
- Well-separated clusters: clear block structure.
- Overlapping clusters: many intermediate responsibilities across columns.
- Outliers: diffuse responsibilities across many components.

For large N, dimensionality reduction (t-SNE/UMAP) colored by MAP labels or maximum responsibility can provide a 2D summary.
