# Ridge & Lasso Regression – Metrics & Evaluation

## Regularization Penalties

### L2 Penalty (Ridge Regression)
- **Formula**: `λ * Σ(wᵢ²)` for i = 1..p coefficients
- **Effect**: Quadratic penalty on coefficient magnitude
- **Behavior**: Smooth shrinkage of all coefficients toward zero (but never exactly zero)
- **Geometric interpretation**: Constrains coefficients to lie within an L2 ball (hypersphere)

### L1 Penalty (Lasso Regression)
- **Formula**: `λ * Σ|wᵢ|` for i = 1..p coefficients
- **Effect**: Linear penalty on absolute coefficient magnitude
- **Behavior**: Sparse shrinkage — drives coefficients to exactly zero (feature selection)
- **Geometric interpretation**: Constrains coefficients to lie within an L1 diamond (hypercube with corners on axes)

## Hyperparameter Tuning (λ)

### Cross-Validation Strategy
- **k-fold CV** (typically k=5 or k=10) is the gold standard
- **Grid search** over logarithmic λ range (e.g., 10⁻⁴ to 10⁴)
- **Objective**: Minimize validation MSE (or maximize validation R²)
- **One-standard-error rule**: Choose simplest model (larger λ) within 1 SE of minimum MSE for better generalization
- **Nested CV**: Outer loop for performance estimation, inner loop for λ selection — avoids optimistic bias

### Why Not AIC/BIC?
- AIC/BIC derived from likelihood theory assuming fixed model dimension
- Regularized models have **effective degrees of freedom** < p, complicating information criteria
- CV directly estimates prediction error; more reliable for regularized models
- Some extensions exist (e.g., generalized CV, approximate df for Ridge), but CV remains preferred

### Adjusted R² for Regularized Models
- Classical adjusted R² penalizes model complexity via p/n
- Regularized models: use **effective df** = Σ[dᵢ/(dᵢ + λ)] (Ridge, via SVD) or count of non-zero coefficients (Lasso)
- Better: report **cross-validated R²** or **out-of-sample R²**

## Bias–Variance Trade-off

- **λ = 0**: OLS — low bias, high variance (especially under multicollinearity or p ≈ n)
- **λ → ∞**: All coefficients → 0 — high bias, low variance
- **Optimal λ**: Balances squared bias and variance to minimize total prediction error
- **Ridge**: Smooth trade-off; all coefficients shrink proportionally
- **Lasso**: Trade-off with sparsity; some coefficients zeroed out, others shrunk

## Coefficient Shrinkage vs. Selection

| Aspect | Ridge (L2) | Lasso (L1) |
|--------|------------|------------|
| Shrinkage | All coefficients shrink toward zero | Coefficients shrink; some to exactly zero |
| Selection | No feature selection (all features retained) | Automatic feature selection (sparse solutions) |
| Stability | Stable under correlation; keeps all correlated features | Unstable under high correlation; arbitrarily selects one |
| Interpretability | Harder (many small coefficients) | Easier (few non-zero coefficients) |
| Use case | Many small effects, correlated features | Few large effects, need interpretable model |

## Elastic Net Blending

- **Formulation**: `λ₁ * Σ|wᵢ| + λ₂ * Σ(wᵢ²)` (or equivalently `α * L1 + (1-α) * L2` with overall λ)
- **Benefits**:
  - Group selection: keeps correlated features together (like Ridge)
  - Sparsity: performs feature selection (like Lasso)
  - Handles p >> n where Lasso saturates (selects at most n features)
- **When to use**:
  - Highly correlated predictors with true group effects
  - p >> n with many relevant features
  - Need sparsity + stability

## MSE: Validation vs. Train

- **Training MSE**: Monotonically increases with λ (more regularization → worse fit to training data)
- **Validation MSE**: U-shaped curve; minimum at optimal λ
  - Left of minimum: under-regularized (high variance, overfitting)
  - Right of minimum: over-regularized (high bias, underfitting)
- **Gap analysis**: Large train–validation gap indicates overfitting (λ too small); similar high MSE indicates underfitting (λ too large)

## Effect on Multicollinearity

### Without Regularization (OLS)
- High variance in coefficient estimates
- Large standard errors; signs may flip with small data changes
- Interpretability compromised

### With Ridge
- Stabilizes coefficient estimates by adding λ to diagonal of XᵀX
- Reduces variance substantially; introduces small bias
- Correlated features share coefficient magnitude (coefficients split)
- Prediction often improves dramatically

### With Lasso
- Tends to select one feature from a correlated group arbitrarily
- Selected feature can change significantly with data perturbations
- May discard useful correlated features entirely

### Recommendation
- **Ridge** preferred when correlated features all have predictive power
- **Lasso** when only one/some of correlated set are truly relevant
- **Elastic Net** compromise for correlated groups that are jointly predictive