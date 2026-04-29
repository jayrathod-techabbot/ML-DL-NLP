# Principal Component Analysis (PCA) – ASCII Diagrams

## Overview
This document contains ASCII visualizations of key PCA concepts, processes, and geometric interpretations. Each diagram is designed to illustrate fundamental PCA mechanics through text-based representations.

---

## 1. Data → PCA → Principal Axes Diagram

### Original Data Cloud (2D)
```
  y-axis (Feature 2)
    ^
  4 +               *     *
    |           *       *
  3 +         *           *
    |       *               *
  2 +     *                   *     *
    |       *               *       *
  1 +         *           *           *
    |           *     *               *
  0 +-------------------------------> x-axis (Feature 1)
    0         1         2         3         4
```
*Scattered data points showing positive correlation between features*

### Mean-Centered Data
```
  y-axis (Feature 2)
    ^
  2 +     *           *                   *
    |       *                               *
  1 +         *                           *
    |           *                       *
  0 +-------*-------*-------*-------*-------> x-axis (Feature 1)
    +         *   *           *       *
 -1 +             *               *   *
    +                 *           *
 -2 +                     *   *
    -2        -1         0         1         2
```
*Data shifted so mean is at origin (0,0)*

### Principal Axes Overlay
```
  y-axis (Feature 2)
    ^
  2 +         *                           *
    |           *       \               *
  1 +             *      \           *
    |               *      \       *
  0 +-------*-------*--\----*-------*------->
    +         *   *      \PC2  *   *
 -1 +             *        \   *
    +                 *      \ *
 -2 +                     \|/
                         PC1 (λ₁)
```
*PC1 (solid line) captures maximum variance direction*
*PC2 (dashed line) orthogonal to PC1*

---

## 2. Variance Explained Bar Chart

### Individual Explained Variance Ratio
```
Explained Variance by Component

PC  | Value |  Bar Chart (each # ≈ 5%)
----|-------|----------------------------
 1  | 45.2% |  #########################################
 2  | 24.8% |  #######################
 3  | 12.3% |  ###########
 4  |  7.1% |  #######
 5  |  4.2% |  ####
 6  |  2.8% |  ##
 7  |  1.9% |  #
 8  |  1.7% |  #
----|-------|
Σ   |100.0% |
```
*Visual representation shows dominance of first two components (70%)*

### Comparative Bar Chart (Multiple Datasets)
```
Dataset A vs Dataset B - Variance Distribution

Component   Dataset A    Dataset B
--------    ---------    ---------
PC1:        #####       ######
PC2:        ####        #####
PC3:        ###         ####
PC4:        ##          ###
PC5:        #           ##
```
*Dataset A has more concentrated variance (fewer dominant PCs)*

---

## 3. Scree Plot (Eigenvalues vs. Component Number)

### Linear Scale Scree Plot
```
Eigenvalue (λ)
  5.0 |  *
      |   \
  4.0 |    *        *
      |     \      / \
  3.0 |      *    *   \
      |       \  /     *
  2.0 |        *        \
      |                 *\
  1.0 |                  * *
      |                   \*
  0.5 |                    * *
      +                     * \
  0.0 +----------+----------+--+---> Component Number
      0          3          6   9

         PC1   PC2   PC3   PC4   PC5
```
*Sharp "elbow" at PC3 suggests retaining 2-3 components*

### Log-Scale Scree Plot
```
Log(Eigenvalue)
  1.0 |  *
      |   \
  0.8 |    *         *
      |     \       / \
  0.6 |      *     *   *
      |       \   /     \
  0.4 |        * *         *
      |                    * \
  0.2 |                     * *
      |                      * \
  0.0 +-----------------------*--+-->
      0    2    4    6    8    10   12
               Component Number
```
*Log scale reveals long tail of smaller eigenvalues*

### Parallel Analysis Comparison
```
Actual vs Random Data Eigenvalues

λ
  4 +  Actual Data    *
    |                 | \
  3 +                 *   \      Random (95%)
    |                 |     \      * * *
  2 +                 *       \  * * * *
    |                 |         * * * *
  1 +        Random   |           * * * *
    |        Data     |             * * *
  0 +  * * * * * *    |               *
    +-----------------+-------------------> PC
      1   2   3   4   5   6   7   8   9

Components 1-2 significant (above random line)
```

---

## 4. 2D Projection Showing PC1/PC2 Axes

### Data Cloud in Original Space
```
  Feature 2
    ^
  4 +           *           *
    |         *   *       *   *
  3 +       *       *   *       *
    |     *           *           *
  2 +   *               *       *   *
    | *                   *   *       *
  1 +                       *           *
    +-------+-------+-------+-------+---> Feature 1
    1       2       3       4       5
```

### After PCA Transformation (Rotated to PC Space)
```
  PC2 (orthogonal)
    ^
  3 +       *           *
    |                                 *
  2 +   *       *                   *
    |         *   *               *    *
  1 +     *       *           *       *
    |   *   *   *   *       *           *
  0 +-----------------------------------> PC1 (max var)
    |   *   *   *   *   *   *   *   *   *
 -1 +     *       *           *       *
    |         *   *               *    *
 -2 +   *       *                   *
    |                                 *
 -3 +       *           *
      -3  -2  -1   0   1   2   3   4   5
```
*Axes rotated to align with maximum variance directions*
*PC1 arrow: ====================================> (longest spread)*
*PC2 arrow: ^ (orthogonal, shorter spread)*

### With Loading Vectors
```
  PC2
   ^                  /| Feature B
   |                /  | (high loading)
   |              /    |
 2 +            /      |
   |          /        |
   |        /          |
 1 +      /    *   *   |
   |    /        *     |
   |  /              * |
 0 +-/----------------*---> PC1
   /|                *  |
  / |              *    |
-1 +            *      |
   |        Feature A   |
   |          (low)    |
-2 +                    |
      -2  -1   0   1   2
```
*Feature A: Strong positive loading on PC1*
*Feature B: Strong positive loading on both PC1 and PC2*

---

## 5. Biplot (Scores + Loadings)

### Basic Biplot Structure
```
  PC2
   ^                  ↑
   |                ↗ | Feature 3
   |              ↗   |
 2 +            ↗     |
   |          ↗  ● ● ● |
   |        ↗          |
 1 +      ↗  ● ● ●     |
   |    ↗              |
   |  ↗    ● ● ● ● ●   |
 0 +←------------------●---> PC1
   |  ↗    ● ● ●       |  
   |    ↗              | Feature 1
-1 +      ↗  ● ● ●     |↗
   |          ↗       ↗|  
-2 +            ↗     | Feature 2
   |              ↗   |
      -3  -2  -1   0   1   2   3

● = Score (observation)
↑ = Loading (variable direction)
```

### Interpreted Biplot
```
  PC2 (15% var)
   ^                  ↑ Var3 [High Quality]
   |                ↗ |
   |              ↗   |        ● Premium
 2 +            ↗     |         Customers
   |          ↗  ● ● ● |
   |        ↗          |
 1 +      ↗  ● Regular  |
   |    ↗    ● ● ●      |
   |  ↗                  
 0 +←------------------●---> PC1 (55% var)
   |  ↗    ● ● Budget  
   |    ↗  Customers   |  
-1 +      ↗  ● ● ●     |↗
   |          ↗       ↗|  Var1 [Price]
-2 +            ↗     |↗  Var2 [Quality]
   |              ↗   |
      -2  -1   0   1   2   3

Interpretation:
- Premium customers: High on Var2, Var3
- Budget customers: High on Var1 (low price)
- Var1 negatively correlated with Var2/Var3
```

### Multi-Variable Biplot
```
        PC2
         ↑
    Var5 |       ●   ●
         |     ●   ●   ●
         |   ●          Var4
      2  + ●               ●
         |                  |
         |     ●   ●       |
    1    | ●   ●   ●   ●   |  Var3
         |                  |
         |   ●   ●   ●   ● |  
    0  ←●-----------●--●--|--●---> PC1
         | Var1  ●   ●   ● |  Var2
         |     ●   ●   ●   |
   -1    |   ●   ●   ●      |
         |                  |
         |   ●   ●          |
   -2   +                   |
            -3  -2  -1  0  1  2  3

Variables on same side → positive correlation
Variables opposite → negative correlation  
Variables perpendicular → uncorrelated
```

---

## 6. Before/After Dimensionality Reduction

### High-Dimensional Data (3D view)
```
     z-axis (Feature 3)
       ^
       |   ●       ●
     3 +     ●   ●   ●
       |      \ /     \
     2 +       ●       ●
       |       |         \
     1 +       ●         ●
       |       |           \
     0 +-------●-----------●---> y-axis
       |     /             /
   -1 +   ●             ●
       | /             /
   -2 + ●           ●
       +-------------------> x-axis (Feature 1)
       -2  -1   0   1   2   3
```
*3D clustered data with elongated structure*

### After PCA → 2D Projection
```
           PC2
            ^
          3 +                       Cluster 2
            |                     ●       ●
          2 +                  ●      ●   ●
            |                ●            ●
          1 +              ●    Cluster 1   ●
            |           ●   ●
          0 +----------●------●-----------●---> PC1
            |       ●   ●
         -1 +    ●      Cluster 3
            |  ●            ●
         -2 +                     ●
            |                       ●
         -3 +                       ●
            -4  -3  -2  -1   0   1   2   3   4

*Structure preserved in lower dimension*
*Clusters remain separable*
```

### Information Loss Visualization
```
Original 3D                    Projected 2D
      z                           ^
      |  ●                       y|  ●  
      | / \                      --●-------→ x
    ──●----●───                 / |  |
     /|   /|                    /  |  |
    ● |  ● |        loses:      ●   |  ●
     \|   \|                  /    |  |
    ──●----●───               ●-----●--●
      |   /                      |
      |  ●                       |
      +                          |
     / \                         |
    ●   ●                        v

Projection loses depth (z-axis) information
Points with different z may overlap in 2D
```

---

## 7. Cumulative Variance Plot

### Cumulative Explained Variance Curve
```
Cumulative Variance Explained (%)
100 |                                      *
     |                                   **
  90 |                                **
     |                             **
  80 |                          **
     |                       **
  70 |                    **
     |                 **     ← Target (85%)
  60 |              **
     |           **
  50 |        **
     |     **
  40 |  **
     | **
  30 |*
     |
  20 |*
     |
  10 |*
     |
   0 +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+-->
     0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
               Number of Components (k)
```
*Elbow visible at k=3 (diminishing returns start)*

### Step Function (Discrete)
```
100 |                                       ┌──────
     |                                   ┌───┘
  90 |                             ┌──────┘
     |                       ┌─────┘
  80 |                 ┌─────┘           ┌───── Target 85%
     |           ┌─────┘           ┌─────┘
  70 |     ┌─────┘           ┌─────┘
     | ┌───┘           ┌─────┘
  60 | └─────┐     ┌───┘
     |       └─────┘
  50 |     ┌───┐
     | ┌───┘   └───┐
  40 | └───┐   ┌───┘
     |     └───┘
  30 |     │   ┌─────┐
     | ┌───┘   └───┬─┘
  20 | └───┐   ┌───┘
     |     └───┘
  10 | ┌───┐
     | └───┘
   0 +---------------------------------------->
     1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
```
*Step function shows discrete jumps at each component*

### Comparison of Datasets
```
Cumulative Variance
100 | Dataset A (dense)        ────────────────
     |                         \           ┌─┘
  80 |                          \         ┌─┘
     |                           \       ┌─┘
  60 | Dataset B (sparse)        \ ┌─────┘
     |                            \/   ┌─┘
  40 |                             ┌───┘
     |                      ┌──────┘
  20 |                ┌─────┘
     |         ┌──────┘
   0 +─────────┬────────────────────────────────>
     0         5        10        15        20

Dataset A: 90% variance in 5 components
Dataset B: 90% variance in 15 components
```

---

## 8. Covariance Matrix Eigen-Decomposition Schematic

### Original Data Matrix
```
X (n × p) = [x₁ x₂ ... xₚ]

Sample 1: [ x₁₁  x₁₂  ...  x₁ₚ ]
Sample 2: [ x₂₁  x₂₂  ...  x₂ₚ ]
   ...        ...   ...  ...   ...
Sample n: [ xₙ₁  xₙ₂  ...  xₙₚ ]
```

### Covariance Matrix Construction
```
Step 1: Center data (subtract column means)
X̃ = X - 1·μᵀ

Step 2: Compute covariance
            1
Σ = ──────── · X̃ᵀ · X̃
    (n - 1)

      [ σ₁₁  σ₁₂  ...  σ₁ₚ ]
      [ σ₂₁  σ₂₂  ...  σ₂ₚ ]
Σ =  [  ...   ...  ...  ...  ]   (p × p symmetric matrix)
      [             ...   ...  ]
      [ σₚ₁  σₚ₂  ...  σₚₚ ]
```

### Eigen-Decomposition
```
Σ · V = V · Λ

Where:
  [σ₁₁ σ₁₂ ...]   [v₁₁ v₁₂ ...]   [λ₁ 0  ...]
  [σ₂₁ σ₂₂ ...]   [v₂₁ v₂₂ ...]   [0  λ₂ ...]
  [ ...  ... ...]·[...  ... ...] = [... ...  ...]
  [          ]   [         ]   [       ...]
  [σₚ₁ σₚ₂ ...]   [vₚ₁ vₚ₂ ...]   [0  0  ...λₚ]

   Σ     =     V      ·    Λ      ·      Vᵀ
(p×p)      (p×p)      (p×p)        (p×p)
```

### Geometric Interpretation
```
Original Space                  Eigen-Space
      ^ y                             ^ v₂ (PC2)
      |                               |
      |      Data Cloud               |      Data Cloud
      |  (elliptical shape)           |  (axis-aligned)
      |      /|\                      |      /|\
      |    /  |  \                    |    /  |  \
      |  /    |    \        Rotate    |  /    |    \
      |/______|_____\    + Scale  →   |/______|_____\
     /|       |     \                /|       |     \
   /  |       |       \            /  |       |       \
      |       ↑       /            |       ↑       /
      |    v₁ (PC1)  /             |    λ₁½   /   (scaled)
      |--------------> x            |--------------> v₁

Rotation: Align axes with eigenvectors
Scaling:  Scale by √λ (standardize variance)
```

### Matrix Operations Flow
```
Data X (n×p)
    │
    ▼
Center: X̃ = X - mean(X)
    │
    ▼
Covariance: Σ = (X̃ᵀX̃)/(n-1)  [p×p]
    │
    ▼
Eigendecomposition: Σ = VΛVᵀ
    │
    ├─→ Eigenvectors V = [v₁...vₚ]  (Principal axes)
    │
    └─→ Eigenvalues Λ = diag(λ₁...λₚ)  (Variances)
            │
            ▼
    Transform: T = X̃·V  (Scores)
            │
            ▼
    Scores T = [t₁...tₚ] where t_k = X̃·v_k
```

### Eigenvalue Spectrum Example
```
λ values on diagonal of Λ:

Λ = diag( [ 4.2,  1.8,  0.6,  0.3,  0.1 ] )

Variance explained:
  λ₁=4.2 → 4.2/7.0 = 60.0%
  λ₂=1.8 → 1.8/7.0 = 25.7%
  λ₃=0.6 → 0.6/7.0 =  8.6%
  λ₄=0.3 → 0.3/7.0 =  4.3%
  λ₅=0.1 → 0.1/7.0 =  1.4%
                          -----
  Total variance:          100.0%
```

### Properties Visualized
```
Symmetry:
  Σ = Σᵀ  →  Matrix equals its transpose
  
  [a b c]   [a d g]
  [d e f] = [b e h]  → b=d, c=g, f=h
  [g h i]   [c f i]

Positive Semi-Definite:
  All eigenvalues ≥ 0
  λᵢ ≥ 0 for all i

Trace = Total Variance:
  tr(Σ) = σ₁₁ + σ₂₂ + ... + σₚₚ
        = λ₁ + λ₂ + ... + λₚ
        = Σ variance of all features
```

---

## Visual Summary: Complete PCA Pipeline

```
  1. Input Data           2. Center Data          3. Covariance
  [x₁ x₂ ... xₚ]    →    [x̃₁ x̃₂ ... x̃ₚ]    →    Σ = X̃ᵀX̃/(n-1)
         ↓                        ↓                        ↓
         │                        │                        │
         └────────────────────────┼────────────────────────┘
                                  │
                                  ▼
                         4. Eigen-Decomposition
                              Σ = VΛVᵀ
                                  │
               ┌───────────────────┼───────────────────┐
               │                   │                   │
               ▼                   ▼                   ▼
      5a. Axes V      5b. Eigenvalues    5c. Scores
       (Directions)    (Magnitudes)     (Transformed)
          v_k            λ_k              T = X̃·V
               │                   │                   │
               └──────────┬────────┼────────┬──────────┘
                          │        │        │
                          ▼        ▼        ▼
                    6a. Scree    6b. CEV    6c. Biplot
                     Plot       Plot      (Scores +
                                             Loadings)
```

---

*Document version: 1.0 | Created: 2026-04-24 | PCA ASCII Visualizations Reference*