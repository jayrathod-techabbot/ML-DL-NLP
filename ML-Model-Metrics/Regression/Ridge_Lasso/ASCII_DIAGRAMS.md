# Ridge & Lasso – ASCII Diagrams & Visualizations

## 1. Coefficient Shrinkage Paths (λ increasing →)

### Ridge (L2) Shrinkage
```
coeff magnitude
  ^
1.0 |   *
     |    \
     |     \
0.5  |      \
     |       \
     |        \
0.0  +--+--+--+--> λ (log scale)
     0  1  2  3

All coefficients shrink smoothly toward zero but never reach exactly zero.
Lines: w₁, w₂, ..., wₚ all approach 0 asymptotically as λ → ∞.
```

### Lasso (L1) Sparsity Path
```
coeff magnitude
  ^
1.0 |   *
     |   |\
0.5  |   | \
     |   |  \
0.0  +---+---+--+--> λ (log scale)
     0   1   2  3
       ^     ^
       |     +-- w₂ hits zero and stays zero
       +-- w₁ zeroed earlier

Coefficients hit exactly zero at finite λ and remain zero.
Vertical drops indicate feature selection events.
```

## 2. Regularization Path Overview (Multiple coefficients vs. log λ)

```
Coefficient value
  ^
  |    Ridge paths (smooth)
  |   /\    /\
  |  /  \  /  \
  | /    \/    \   Lasso paths (kinks → zeros)
0 +---------------------------> log(λ)
  |  |   |   |    |
  |  z₁ z₂ z₃    zₖ  (zeroing points for Lasso)
  |
  +-- Features enter/leave model (Lasso) or shrink gradually (Ridge)
```
- Each line = one coefficient wⱼ(λ)
- Lasso: piecewise linear with kinks; hits zero at finite λ
- Ridge: smooth curves; asymptotically approach zero

## 3. Contour Plots: Loss vs. Constraint Region

### OLS (Unconstrained)
```
     w₂
      ^
      |      OLS contours (ellipses)
      |           *
      |         *   *
      |       *       *
      |     *           *
------+---*---------------*---> w₁
      |   |    minimum
      |
```

### Ridge (L2 Ball Constraint)
```
     w₂
      ^
      |       /\
    1 +      /  \       Ridge constraint: ||w||₂² ≤ t
      |      /    \
      |     /      \
      |    /        \
    0 +---/----------\----> w₁
      |  /            \
   -1 + /              \
      |/
```
- Contours are circles (L2 ball)
- Solution = OLS contour tangent to circle
- Typically all coordinates non-zero (shrunk)

### Lasso (L1 Diamond Constraint)
```
     w₂
      ^
      |       /\
    1 +      /  \       Lasso constraint: ||w||₁ ≤ t
      |     /      \
      |    /        \
      |   /          \
    0 +--*------------*---> w₁
      | /              \
   -1 +/                \
      |
```
- Constraint region is diamond (L1 ball) with corners on axes
- Corners on axes → probability of exact zero coefficients
- Tangency at corner ⇒ wⱼ = 0 (feature excluded)

## 4. Bias–Variance Trade-off Curve

```
Total error
  ^
  |                              /
  |                             /
  |                            /
  |                           /
  |                          /
  |                         /
  |                        /
  |                       /
  |                      /
  |                     /
  |                    /
  |                   /
  |                  /
  |                 /
  |                /
  |               /
min|--------------*-------------------> λ (log)
  |             opt
  |
  +-- Bias increases with λ (right)
  +-- Variance decreases with λ (right)
  +-- Optimal λ balances both (minimum total error)
```

## 5. Correlation Structure: Before vs. After Ridge

### Before Regularization (OLS)
```
Features:   X₁    X₂    X₃
          ┌-----------------┐
X₁        |  1.0  0.95  0.92 |
X₂        |  0.95  1.0  0.90 |   High pairwise correlations
X₃        |  0.92  0.90  1.0 |   → unstable coefficient estimates
          └-----------------┘
```

### After Ridge (effective correlation of coefficient estimates)
```
Ridge shrinks coefficient covariance:
          ┌-----------------┐
X₁        |  1.0  0.60  0.55 |
X₂        |  0.60  1.0  0.52 |   Much reduced correlations
X₃        |  0.55  0.52  1.0 |   → more stable estimates
          └-----------------┘
```
Ridge adds λI to XᵀX, reducing condition number and stabilizing inversion.

## 6. Feature Selection by Lasso (Coefficient Trajectory)

```
Step 0 (λ large):   [0, 0, 0, 0]   — all zero
                      ↑ no features selected

Step 1 (λ medium):  [0, 3.2, 0, 1.1] — two features enter
                      ↑     ↑
                     w₂    w₄

Step 2 (λ small):   [1.5, 2.8, 0, 0.9] — third feature enters
                     ↑     ↑        ↑
                    w₁    w₂       w₄

Step 3 (λ→0):       [2.1, 3.0, 0.8, 1.0] — w₃ enters but w still sparse
(OLS)               ↑     ↑        ↑     ↑
                   all four non-zero; w₃ smallest
```
Lasso produces sparse models; zero coefficients correspond to excluded features.

## 7. Elastic Net Mixing (L1 vs. L2 influence)

```
Mixing parameter α ∈ [0,1]
α = 1.0 → pure Lasso (sparse, selection, possible instability)
         *
        / \
       /   \
α=0.5 →     — Elastic Net (group selection + sparsity)
     \     /\
      \   /  \
       \ /    \
α = 0.0 →     — pure Ridge (shrinkage, no zeros, stable)

For fixed λ:
- α near 1: behaves like Lasso (sparsity dominates)
- α near 0: behaves like Ridge (stability/grouping dominates)
```
Elastic Net: `α||w||₁ + (1-α)||w||₂²` (with overall strength λ).
For highly correlated features, α ≈ 0.5 often outperforms extremes.
