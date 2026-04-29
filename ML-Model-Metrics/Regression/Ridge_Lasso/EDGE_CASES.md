# Ridge & Lasso – Edge Cases & Practical Considerations

## 1. λ Selection: CV vs. Information Criteria

| Method | Pros | Cons | Typical Use |
|--------|------|------|-------------|
| **k-fold CV** | Direct prediction error estimate; model-agnostic; widely understood | Computationally expensive; random variation across folds; can overfit to validation set if not nested | Default choice; production systems; reporting performance |
| **Generalized CV (GCV)** | Closed-form for Ridge; no folds needed; fast | Approximate; assumes i.i.d. errors; less reliable for Lasso | Quick Ridge exploration; large datasets |
| **AIC/BIC with df** | Fast; theoretical grounding | Effective df tricky for Lasso (nonlinear shrinkage); not reliable for strong regularization | Exploratory analysis; small problems |
| **Stability selection** | Robust to noise; controls FDR | Very computationally intensive | High-stakes feature selection; genomics |

**Recommendation**: Use nested CV for unbiased performance estimation. For hyperparameter screening on very large datasets, GCV (Ridge) or approximate Lasso path heuristics can seed the grid before full CV.

## 2. Standardization Necessity

### Why Standardize?
Penalty term `λ Σ|wⱼ|` or `λ Σwⱼ²` treats all coefficients equally. If features on different scales:
- Feature X in [0,1]: w might be ~10
- Feature Z in [0,1000]: w might be ~0.01
- Same predictive power → different penalty contributions → unfair shrinkage

### Proper Preprocessing
1. **Center** y and X (mean zero)
2. **Scale** X columns to unit variance (std=1)
3. Fit regularized model on standardized data
4. **Transform back** coefficients to original scale for interpretation:
   - For Ridge/Lasso: `w_original = w_std / σ_X`, `intercept = ȳ - Σ w_originalⱼ * μ_Xⱼ`

### When Not to Standardize?
- All features already on same natural scale (e.g., all percentages)
- Domain-specific units must be preserved (then explicitly justify unequal shrinkage)
- Binary indicators sometimes left unscaled (but be consistent)

### Implementation Gotcha
Many libraries (scikit-learn's Ridge/Lasso) standardize by default; check `normalize`/`standardize` flags. If preprocessing manually, disable library standardization to avoid double-scaling.

## 3. Correlated Features Handling

### Ridge Behavior
- Keeps all correlated features in model
- Splits coefficient magnitude among them
- Coefficients of correlated predictors are pushed toward each other (similar values)
- Example: if X₁ and X₂ are 0.95 correlated and both predictive, Ridge gives w₁ ≈ w₂ rather than w₁=5, w₂=0

### Lasso Behavior
- Selects one feature from a correlated group (arbitrarily)
- Discards others even if they have predictive power
- Selection is unstable: small data perturbations can switch which feature is chosen
- **Consequence**: Lasso may select non-causal but correlated proxy repeatedly across CV folds, hurting reproducibility

### Why the Difference?
- L2 ball: curved boundary — tangent rarely on axes unless OLS solution is axis-aligned
- L1 diamond: corners on axes — when OLS contour hits corner, one coefficient zeroed
- Under correlation, OLS coefficient paths can hit corners in L1 but not in L2

## 4. Lasso Instability Under High Correlation

### Symptoms
- Large variance in selected features across bootstrap samples
- Different CV folds select different subsets
- Coefficient signs may flip
- Model interpretation becomes unreliable

### Mitigations
1. **Use Elastic Net** (α ≈ 0.5): retains groups of correlated features
2. **Use Ridge** if prediction, not interpretation, is goal
3. **Pre-cluster** correlated features and use group representatives
4. **Relaxed Lasso**: Apply Lasso for selection, then OLS (or Ridge) on selected subset for coefficient estimation
5. **Stability selection**: Subsample and aggregate selections

## 5. When to Use Ridge vs. Lasso vs. Elastic Net

### Use Ridge when:
- Many small/medium effects
- Features highly correlated (multicollinearity present)
- Primary goal is prediction accuracy, not interpretability
- p < n and n reasonably large
- You expect all features to contribute

### Use Lasso when:
- Few large effects, many null/small effects
- Need interpretable, sparse model
- Feature selection is required (e.g., for cost, measurement)
- p < n and you want to reduce feature count
- Features are approximately uncorrelated

### Use Elastic Net when:
- Correlated features with group effects (all in group matter)
- p >> n (Lasso saturates at min(n,p) nonzeros; EN can select more)
- Want sparsity but more stable selection than pure Lasso
- Prior domain knowledge suggests grouped predictors

## 6. Over-shrinkage (λ Too High)

### Symptoms
- All coefficients near zero (Ridge) or exactly zero (Lasso)
- Training and validation MSE both high and similar
- Model essentially predicts mean (or zero if centered)
- Underfitting regime

### Detection
- Plot λ-path: if optimal λ at grid maximum, expand grid higher but also check very small λ
- Compare to null model (intercept-only); regularized model should beat null
- Learning curves: if both train and val error high at all λ, may need more features or different model class

### Remedies
- Expand λ grid lower (e.g., 10⁻⁶)
- Check preprocessing (standardization errors can cause pathological shrinkage)
- Consider that signal may be weak — compare against simple baselines
- For Lasso: switch to Ridge or Elastic Net (less aggressive shrinkage)

## 7. Numerical Stability

### Ridge Improves Conditioning
- OLS: solve (XᵀX)w = Xᵀy; condition number κ(XᵀX) can be huge under collinearity
- Ridge: solve (XᵀX + λI)w = Xᵀy; adds λ to eigenvalues → κ reduced
- For λ > 0, XᵀX + λI is always invertible even if XᵀX singular (p > n)
- Enables unique solution in high-dimensional regime

### Lasso Numerical Issues
- Coordinate descent is stable but can be slow for highly correlated features
- Near-zero coefficients can oscillate near zero across λ
- Use warm starts along λ path for efficiency and stability
- Standardization critical; unscaled features cause slow convergence

### Implementation Recommendations
- Use SVD/Ridge closed form for Ridge when n < p or moderate size
- Use path algorithms (LARS for Lasso, cyclical coordinate descent for EN) with warm starts
- Set convergence tolerance tight (e.g., 1e-6) for coefficient precision
- Check for perfect separation or quasi-complete separation in GLM extensions

## 8. High-Dimensional Regime (p >> n)

### OLS
- Infinite solutions (underdetermined); minimum-norm solution via pseudoinverse
- Extreme overfitting; zero training error possible
- Not usable without regularization

### Ridge (p >> n)
- Unique solution exists (λ > 0 ensures invertibility)
- All coefficients typically non-zero (at most n can be "large"; rest very small)
- Effective df ≈ min(n, p) for small λ; decreases with λ
- Predictions can be good; interpretation hard (many tiny coefficients)

### Lasso (p >> n)
- Selects at most n non-zero coefficients (for λ above threshold)
- Sparsity helpful for interpretation, but may miss important features
- Grouped correlated features: Lasso picks ≈ 1 per group → information loss
- **Elastic Net advantage**: Can select > n features when grouped

### Practical Strategies for p >> n
1. **Screen then fit**: Use marginal screening (e.g., sure independence screening) to reduce p to manageable size, then apply EN
2. **EN with α ≈ 0.5**: Better grouping behavior
3. **Two-stage**: Lasso for selection, Ridge on selected subset for stable coefficients
4. **Prior knowledge**: Incorporate group structures or penalties

## 9. Group Selection Limitation

### Lasso Group Selection Problem
If true model includes a group of k correlated predictors each with effect size β:
- Lasso tends to select only ~1 from the group (especially if k large)
- Power to detect the group reduced; some true signals missed
- Selected feature can be arbitrary (not necessarily the most causal)

### Why?
L1 penalty's geometry (diamond) favors solutions on axes. With correlated features, OLS contours align with axes poorly; Lasso corners exclude most of the group.

### Solutions
- **Elastic Net**: L2 component encourages grouping
- **Group Lasso**: Structured sparsity on predefined groups
- **Cluster Lasso**: Cluster correlated features first, then select groups
- **PCA/Ridge on groups + sparse selection**: Two-stage methods

## 10. Adaptive Lasso

### Motivation
Ordinary Lasso's shrinkage is symmetric and degree-independent. Large coefficients are shrunk too much; small ones may be zeroed unnecessarily.

### Method
Weighted L1 penalty: `λ Σ (|wⱼ| / |w̃ⱼ|^γ)`
- w̃ⱼ: initial consistent estimate (e.g., Ridge or OLS if n > p)
- γ > 0 (typically γ = 1)
- Features with large initial estimates penalized less

### Properties
- **Oracle property**: Under regularity conditions, selects correct model (consistent variable selection) and estimates coefficients efficiently (asymptotically normal)
- Reduces bias for large coefficients
- Requires initial estimate → two-stage procedure

### When to Use
- Sample size sufficient for reasonable initial estimate
- Want both selection and low bias in effect size estimates
- Can afford extra computation (two stages + CV for λ)

### Caveats
- Initial estimate must be consistent (Ridge works for n < p if λ→0 appropriately)
- In high dimensions, use Ridge initial with λ tuned by CV
- Not a panacea: if all signals are weak, adaptive gains limited