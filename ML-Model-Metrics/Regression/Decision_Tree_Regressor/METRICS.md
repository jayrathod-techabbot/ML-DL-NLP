# Decision Tree Regressor: Metrics & Evaluation

## Splitting Criterion: Variance Reduction (MSE Reduction)

### Mathematical Foundation
At each node, Decision Tree Regressor selects the split that maximizes the reduction in variance (Mean Squared Error):

```
Criterion = MSE(parent) - [weighted_MSE(left) + weighted_MSE(right)]
```

Where:
- `MSE(node) = (1/n) * Σ(y_i - mean_y)²` (variance of target in node)
- Split quality = variance reduction = parent variance - weighted child variances
- Equivalent to minimizing Sum of Squared Errors (SSE)

### Why Variance Reduction?
- **Regression goal**: Predict continuous values → minimize squared error
- **Gini impurity** (classification) measures class purity → not suitable for continuous targets
- **Variance** directly measures spread around mean → optimizing splits reduces prediction error

---

## Leaf Node Prediction

### Standard Approach: Mean Target
- **Leaf value** = mean of all training samples reaching that leaf
- **Rationale**: Mean minimizes SSE for that region (L2 loss optimal)
- **Formula**: `y_leaf = (1/n_leaf) * Σ(y_i)` for all i in leaf

### Alternative: Median Target
- **Leaf value** = median of samples
- **Rationale**: Median minimizes Sum of Absolute Errors (SAE/L1 loss)
- **When to use**: Robust to outliers in leaf nodes

---

## Prediction Intervals via Tree Quantiles

### Concept
Decision trees can provide uncertainty estimates by tracking quantile distributions at each leaf.

### Implementation
1. **Store quantiles** at each leaf (e.g., 5th, 50th, 95th percentiles)
2. **Prediction interval** = [q_low(q), q_high(1-q)] for confidence level (1-2q)
3. **Width interpretation**: Interval width reflects local uncertainty

### Advantages
- Non-parametric → no distributional assumptions
- Adapts to heteroscedasticity (varying uncertainty across feature space)

---

## Residuals Analysis

### Purpose
Residuals = `y_true - y_pred` help diagnose model assumptions.

### Homoscedasticity Check
- **Homoscedasticity**: Constant variance of residuals across predictions
- **Diagnosis**: Plot residuals vs. predicted values
  - Random scatter → assumption holds
  - Funnel/megaphone pattern → heteroscedasticity present

### Implications
- **Violation**: Standard error estimates unreliable, confidence intervals incorrect
- **Detection via residuals plot**:
  - Pattern 1: Increasing spread → heteroscedasticity
  - Pattern 2: U-shaped curve → missing non-linearity
  - Pattern 3: Clustering → outliers or subpopulation effects

---

## R² Score Adaptation

### Definition
Standard R² (coefficient of determination):
```
R² = 1 - (SS_res / SS_tot)
where:
  SS_res = Σ(y_i - ŷ_i)²  (residual sum of squares)
  SS_tot = Σ(y_i - mean_y)²  (total sum of squares)
```

### sklearn's `score()` method
- Returns R² for DecisionTreeRegressor
- **Interpretation**:
  - R² = 1.0 → perfect fit
  - R² = 0.0 → predict mean for all samples
  - R² < 0.0 → worse than mean predictor

### Adjusted R² (for multiple features)
```
R²_adj = 1 - [(1-R²)*(n-1)/(n-p-1)]
where:
  n = samples, p = features
```
Penalizes adding irrelevant features (though trees naturally select features).

---

## Overfitting Tendency

### Why Deep Trees Overfit
1. **Piecewise constant**: Each leaf memorizes mean of few samples
2. **Zero training error possible**: Create leaf for every sample (depth = n_samples)
3. **High variance**: Small data changes → completely different tree structure
4. **No regularization by default**: `max_depth=None` → grow until pure

### Symptoms
- Training R² ≈ 1.0, Test R² << 1.0
- Predictions jump abruptly between leaves
- Tree becomes uninterpretable (too deep)

### Mitigation Strategies
- **Pre-pruning**: `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_leaf_nodes`
- **Post-pruning**: Cost-Complexity Pruning (ccp_alpha)

---

## Pruning via Cost-Complexity (ccp_alpha)

### Cost-Complexity Objective
Minimize:
```
Loss(T) = SSE(T) + α * |leaves(T)|
where:
  SSE(T) = sum of squared errors on training data
  |leaves(T)| = number of terminal nodes (leaves)
  α = complexity parameter (ccp_alpha)
```

### Trade-off
- **α = 0**: No pruning, full tree (low bias, high variance)
- **α → ∞**: Single leaf (high bias, low variance)
- **Optimal α**: Balance between underfitting and overfitting

### sklearn Implementation
```python
path = estimator.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas, impurities = path.ccp_alphas, path.impurities

# Cross-validate to find optimal ccp_alpha
for alpha in ccp_alphas:
    reg = DecisionTreeRegressor(ccp_alpha=alpha)
    reg.fit(X_train, y_train)
    score = reg.score(X_test, y_test)
```

### Effective Pruning
- Removes branches that don't improve SSE enough to justify complexity
- Produces smaller, more generalizable trees

---

## Comparison: Regression vs. Classification Splitting

| Aspect | Regression (MSE) | Classification (Gini) |
|--------|------------------|----------------------|
| **Target type** | Continuous | Categorical |
| **Node impurity** | Variance = (1/n)Σ(yᵢ - mean)² | Gini = Σ p_k(1-p_k) |
| **Split quality** | Variance reduction | Gini decrease |
| **Leaf output** | Mean (or median) target | Class probabilities, majority class |
| **Optimality** | Mean minimizes SSE | Majority class minimizes misclassification |
| **Loss function** | L2 (squared error) | 0-1 loss (misclassification) |

### Key Insight
- Both criteria measure **purity**: Gini for class labels, variance for continuous values
- **Regression**: Samples in same leaf should have similar target values (low variance)
- **Classification**: Samples in same leaf should belong to same class (low class entropy)

### Mathematical Parallel
```
Gini(t) = 1 - Σ_k (p_k)²  ← analogous to variance for binary case
Variance(t) = Σ_i (y_i - mean)² / n
```
Both decrease split quality when child nodes become more "pure."

---

## Additional Regression-Specific Metrics

### Mean Absolute Error (MAE)
- Less sensitive to outliers than MSE
- Some implementations support MAE splitting (less common)

### Root Mean Squared Error (RMSE)
- `sqrt(MSE)` → same units as target
- Emphasizes large errors

### Mean Absolute Percentage Error (MAPE)
- Percentage-based, useful for business contexts

---

## Best Practices Summary

1. **Start with default MSE splitting** (optimal for L2 loss)
2. **Always prune**: Use `max_depth` or `ccp_alpha` to prevent overfitting
3. **Analyze residuals** to check assumptions and detect heteroscedasticity
4. **Use cross-validation** to tune `max_depth`, `min_samples_leaf`, `ccp_alpha`
5. **Consider MAE splitting only** if outliers are prevalent and robustness needed
6. **Leverage tree's interpretability**: Feature importance via MSE decrease, partial dependence plots
7. **Remember limitations**: Piecewise constant (discontinuous), poor extrapolation
