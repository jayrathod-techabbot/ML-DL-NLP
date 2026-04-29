# Decision Tree Regressor: ASCII Diagrams

## 1. 1D Regression Tree: Piecewise Constant Fitting

### Single Feature Tree Structure
```
Input: X ∈ ℝ (single feature)
Target: y ∈ ℝ

Split Points: x₁, x₂, x₃, ...

Tree:
        [All Data]
         mean = μ₀
         MSE = σ₀²
            │
     ┌──────┴──────┐
     │             │
   x < s₁       x ≥ s₁
   mean = μ₁     mean = μ₂
   MSE = σ₁²     MSE = σ₂²
     │             │
  ┌──┴──┐       ┌──┴──┐
  │     │       │     │
x<s₂ x≥s₂     ...   ...
```

### Piecewise Constant Prediction Function
```
True Function:    f(x) = sin(x) + 0.1x
Tree Prediction:  ŷ(x) = μ_i for x in region R_i

Visual:

y
│
├───────────────────────────────── True function (smooth)
│   ╱╲    ╱╲    ╱╲    ╱╲
│  ╱  ╲  ╱  ╲  ╱  ╲  ╱  ╲
│ ╱    ╲╱    ╲╱    ╲╱    ╲
│
├───┬────┬────┬────┬────┬─── x
   R₁  R₂  R₃  R₄  R₅

Tree Steps:
    y
    │         ┌─────┐
    │    ┌────┘     └────┐
    │ ┌──┘              └──┐
    │┘                      └
    └───────────────────────── x
       μ₁   μ₂   μ₃   μ₄   μ₅
      (constant in each region)
```

---

## 2. Step Function vs. True Function

### Side-by-Side Comparison

```
Scenario: Fitting a smooth function y = x² + noise

True Function (smooth quadratic):
y
│       ●●●●●●●●●●
│     ●●●    ●●●●●
│   ●●          ●●●
│  ●              ●
│ ●                ●
│●                  ●
└─────────────────────── x

Tree Prediction (piecewise constant):
y
│     ┌─────┐
│  ┌──┘     └──┐
│ ┌┘           └─┐
│┘               └
└───────────────────── x
  constant steps
```

### Discontinuity at Split Points
```
At split boundary x = threshold:

True:     y = continuous
          │
          ●
          │\
          │ \
          │  \
          │   \  smooth transition
          │    ●
          │
          └───────── x

Tree:     y = piecewise constant
          │
          ●
          ││
          ││  JUMP at boundary
          ││
          │●
          │
          └───────── x
         threshold
```

---

## 3. Residual Plots: Random vs. Patterned

### Ideal Residuals (Homoscedastic, No Pattern)
```
Residuals (y - ŷ)
│
│   ●  ●     ●
│  ●    ●      ●
│ ●      ●        ●
│          ●      ●
│    ●     ●   ●
│
├─────────────────── ŷ (predicted)
   Random scatter around 0
   Constant variance
```

### Problematic Residuals

**Pattern A: Funnel / Heteroscedasticity**
```
Residuals
│
│   ●●●●●
│    ●●●●●●●
│     ●●●●●●●●●
│      ●●●●●●●●●●●
│
├────────────────── ŷ
   Variance increases with prediction
   → Model struggles with large values
```

**Pattern B: U-shaped (Non-linearity)**
```
Residuals
│
│     ●●●●
│    ●    ●●
│   ●      ●●●
│  ●        ●●●●
│ ●          ●●●●●
│●             ●●●●●●
├────────────────── ŷ
   Systematic bias at extremes
   → Tree may not capture curvature
```

**Pattern C: Clustering / Outliers**
```
Residuals
│
│     ●
│    ●●●
│   ●   ●●
│  ●       ●●
│ ●           ●●
│●              ●●●
├────────────────── ŷ
   Isolated high-magnitude residuals
   → Outliers affecting splits
```

---

## 4. MSE Reduction Visualization at Split

### Finding Optimal Split in 1D

```
Feature: x₁ ∈ [0, 10]
Target: y

Sorted by x₁:
x:  0.5 1.2 1.8 2.5 3.1 4.0 4.7 5.3 6.1 7.2 8.0 9.1
y:  1.2 1.5 1.8 2.2 2.5 3.8 4.1 4.5 5.0 5.2 5.5 5.8

Evaluate candidate splits between consecutive x values:
Split candidates: s ∈ (0.5-1.2), (1.2-1.8), (1.8-2.5), ...

For split at s = 3.4 (between x=3.1 and x=4.0):

Left Node (x < 3.4):          Right Node (x ≥ 3.4):
x: 0.5, 1.2, 1.8, 2.5, 3.1     x: 4.0, 4.7, 5.3, 6.1, 7.2, 8.0, 9.1
y: 1.2, 1.5, 1.8, 2.2, 2.5      y: 3.8, 4.1, 4.5, 5.0, 5.2, 5.5, 5.8

mean_left = 2.04, var_left = MSE_left = 0.166
mean_right = 4.83, var_right = MSE_right = 0.289

Weighted MSE after split:
MSE_after = (5/12)*0.166 + (7/12)*0.289 = 0.235

Parent MSE before split:
mean_parent = 3.72, var_parent = MSE_parent = 2.117

MSE Reduction = 2.117 - 0.235 = 1.882 ← this split's quality

Try many candidate splits → pick s with MAXIMUM MSE reduction
```

### Visualizing Split Quality
```
MSE Reduction vs. Threshold
│
│     ●
│    ● ●
│   ●   ●
│  ●     ●
│ ●       ●
│●         ●
└────────────────── Threshold
    max here
   best split
```

---

## 5. Tree Depth vs. Train/Test RMSE Curve

### Expected Learning Curve

```
RMSE
│                            Overfitting region
│                     ╱╲
│                    ╱  ╲   Test RMSE increases
│                   ╱    ╲  after optimal depth
│      Train      ╱      ╲
│     RMSE ──────╯        ╲
│    ╱╲                    ╲
│   ╱  ╲                   ╲
│  ╱    ╲                  ╲
│ ╱      ╲                 ╲
│╱        ╲                ╲
├──────────┼─────────────────┼── Depth
           Optimal depth
           (max test perf.)
```

**Interpretation**:
- **Shallow trees** (left): High bias → both train & test error high (underfitting)
- **Optimal depth**: Test RMSE minimized
- **Deep trees** (right): Low training error, high test error → overfitting

### Practical Cross-Validation Curve
```
CV Score (neg RMSE)
│
│      ●●●●●
│    ●●    ●●
│  ●●        ●●
│ ●            ●
│●              ●
│                ●
└─────────────────── Depth
       Best depth
```

---

## 6. Feature Importance via MSE Decrease

### Calculation (sklearn's approach)
For each feature f:
```
importance(f) = Σ_{nodes split on f} [N_node / N_total] * MSE_reduction_at_node
```

### Example

```
Tree splits:
1. Root: split on Feature X₁ → MSE reduction = 10.0 (N=1000) → weight = 1.0
   Contribution X₁ = 1.0 * 10.0 = 10.0

2. Left child: split on Feature X₂ → MSE reduction = 3.0 (N=400) → weight = 0.4
   Contribution X₂ = 0.4 * 3.0 = 1.2

3. Right child: split on Feature X₁ → MSE reduction = 5.0 (N=600) → weight = 0.6
   Additional X₁ = 0.6 * 5.0 = 3.0

Total reduction:
  X₁ = 10.0 + 3.0 = 13.0
  X₂ = 1.2

Normalize (sum to 1.0):
  X₁ = 13.0 / 14.2 = 0.915
  X₂ = 1.2 / 14.2 = 0.085

→ X₁ accounts for 91.5% of MSE decrease → primary predictor
```

### Visual Importance Bar Chart
```
Feature Importance (Normalized)
├───────────────────────────────────── X₁ ████████████████████ 0.92
├───────────────────── X₂ ███ 0.08
└─────────────────────────────────────
```

---

## 7. Partial Dependence Diagram (PD Plot) from Tree

### Concept
PD plot shows marginal effect of a feature on predicted outcome, averaging over other features.

### Single Feature PD Calculation
For feature X_j at value x:
```
PD(X_j = x) = (1/N) * Σ_{i=1 to N} ŷ(x_j = x, x_other = x_i_other)
```
For tree: replace each leaf's feature value with x (if X_j used in path), predict, average.

### Single Tree PD Plot (2-feature example, showing X₁)

```
Partial Dependence on X₁
│
│      ●
│     ● ●
│    ●   ●●
│   ●      ●●
│  ●         ●●
│ ●            ●●
│●              ●●
└─────────────────── X₁
   Monotonic ↑
   (positive effect)
```

### Tree-Based PD Characteristics
- **Stepwise**: Piecewise constant → PD plot also piecewise constant
- **Region boundaries**: PD changes only at split values of X₁
- **No extrapolation**: PD flat outside training range of X₁

---

## 8. Quantile Leaf Prediction Intervals

### Concept
Store quantiles at each leaf instead of just mean for uncertainty estimates.

### Leaf Structure with Quantiles
```
Leaf Node:
  Samples: 50
  Quantiles:
    5th percentile:  2.1
   25th percentile:  3.4
   50th percentile (median): 4.2
   75th percentile:  5.1
   95th percentile:  6.3
  Mean: 4.3
```

### Prediction Interval for New Sample
If sample falls in this leaf:
- **Point prediction**: mean = 4.3
- **90% interval**: [2.1, 6.3] (5th to 95th percentile)
- **50% interval**: [3.4, 5.1] (IQR)

### Visual Interval Representation

```
y
│
│          ┌─────── 95th percentile
│       ┌──┘
│    ┌──┘
│ ┌──┘   50th (median)
│┘
├────────── 5th percentile
└────────────────── x
   Uncertainty band
```

### Heteroscedasticity Capture
```
Feature space:
   Low X region: narrow intervals (low variance)
   High X region: wide intervals (high variance)

Tree automatically adapts because:
→ Different leaves have different target variances
→ Quantile widths reflect local σ
```

### Computing Quantiles in sklearn
```python
# Store sample values at each leaf during training
def store_quantiles(tree, X, y, quantiles=[0.05, 0.5, 0.95]):
    leaf_ids = tree.apply(X)
    leaf_values = {}
    for leaf in np.unique(leaf_ids):
        mask = (leaf_ids == leaf)
        y_leaf = y[mask]
        leaf_values[leaf] = np.quantile(y_leaf, quantiles)
    return leaf_values
```

---

## Summary: Key Visual Intuitions

1. **Piecewise constant**: Tree fits stairs to smooth curves → inherent approximation error
2. **MSE reduction**: Split that most reduces variance (spread) around child means
3. **Overfitting curve**: Test error U-shaped vs. depth; need early stopping
4. **Residual patterns**: Diagnose model inadequacies (non-linearity, heteroscedasticity)
5. **Feature importance**: Weighted MSE decrease across all splits using that feature
6. **Partial dependence**: Average marginal effect; step function from tree splits
7. **Prediction intervals**: Leaf sample distribution → quantiles → uncertainty bands

These diagrams illustrate why trees are **interpretable** (clear splits, simple predictions), **limited** (discontinuous, poor extrapolation), and **diagnosable** (residuals, learning curves).
