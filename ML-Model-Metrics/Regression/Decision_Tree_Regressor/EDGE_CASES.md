# Decision Tree Regressor: Edge Cases & Pitfalls

## 1. Piecewise Constant Prediction (Discontinuous Output)

### Problem
- Tree predictions are **piecewise constant** within each leaf region
- **Discontinuities** occur at split boundaries
- True underlying function may be smooth

### Example
```
True function: f(x) = x² (smooth parabola)

Tree with 3-leaf split at x=2, 5:
  Leaf 1 (x<2):     mean = 1.5 → prediction = 1.5
  Leaf 2 (2≤x<5):   mean = 8.0 → prediction = 8.0
  Leaf 3 (x≥5):     mean = 28.0 → prediction = 28.0

At x=1.9:  ŷ = 1.5
At x=2.0:  ŷ = 8.0  ← JUMP
At x=2.1:  ŷ = 8.0
```

### Consequences
- **Poor approximation** of smooth functions unless many leaves
- **Gradients undefined** at boundaries (no derivative information)
- **Sensitivity to threshold**: Small shifts in split point change all predictions in leaf

### Mitigation
- Increase `max_depth` (more leaves → finer steps)
- Use **Random Forest/Gradient Boosting** (ensemble averages smooth predictions)
- Consider **linear models** or **splines** for inherently smooth relationships

---

## 2. High Variance (Deep Trees)

### Problem
Deep trees have **low bias, high variance**:
- Training error → 0 (each leaf fits few samples exactly)
- Test error increases drastically with depth
- Small changes in training data → completely different tree

### Example Scenario
```
Dataset: n=100, p=5, noise=σ

max_depth = 2:   Train RMSE = 2.5, Test RMSE = 2.8  (reasonable)
max_depth = 5:   Train RMSE = 0.5, Test RMSE = 4.2  (overfit)
max_depth = 10:  Train RMSE = 0.0, Test RMSE = 8.1  (memorized)
```

### Causes
- Each split reduces training error regardless of generalization
- Leaves with 1-2 samples: mean = exact training value (noise included)
- No built-in shrinkage/regularization (unlike boosted trees)

### Detection
- Large gap between train and test performance
- Tree structure changes significantly with data resampling
- Predictions fluctuate wildly in local neighborhoods

### Mitigation
- **Pre-pruning**: `max_depth` (typical 3-10), `min_samples_leaf` (50-200)
- **Post-pruning**: `ccp_alpha` via cost-complexity pruning
- **Ensemble methods**: Random Forest or Gradient Boosting (bagging/boosting reduces variance)

---

## 3. Need for Pruning

### Problem
Unpruned tree grows until all leaves are pure (or contain min_samples_leaf samples) → severe overfitting.

### Pruning Strategies

#### Pre-pruning (Early Stopping)
- Stop splitting based on criteria
- Parameters: `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_leaf_nodes`
- **Pros**: Computational efficiency, prevents worst overfitting
- **Cons**: May stop too early; greedy decision at each node not globally optimal

#### Post-pruning (Cost-Complexity Pruning)
- Grow full tree, then prune back nodes that don't improve validation score
- Parameter: `ccp_alpha` (complexity penalty)
- **Pros**: Globally optimal subtree (weakly); better bias-variance trade-off
- **Cons**: More computation, needs validation set or CV

### Visual: Tree Size vs. Error
```
Error
│      Test ───╮
│               ╰─╮
│      Train ─────╯
│
├───────────────┼──── Tree size (nodes)
               Optimal
```

**Choose pruning level where test error minimized**.

---

## 4. Extrapolation Inability (Constant Beyond Leaf Ranges)

### Problem
Tree predicts **constant value** for any x outside training range of its leaf.

### Example
```
Training range: x ∈ [0, 100]
Leaf rule: x < 50 → mean_y = 10
           x ≥ 50 → mean_y = 30

Test sample: x = -10 (below training min)
Prediction: 10 (same as x < 50 leaf)

Test sample: x = 150 (above training max)
Prediction: 30 (same as x ≥ 50 leaf)
```

### Consequences
- **No extrapolation**: Cannot predict trends beyond observed data
- **Dangerous for time series**: Future values beyond historical range become constant
- **Boundary artifacts**: Predictions flat at domain edges

### Contrast with Linear Regression
```
Linear: y = 2x + 5
  x = -10  →  ŷ = -15  (extrapolates trend)
  x = 150  →  ŷ = 305  (extrapolates trend)

Tree: constant in extrapolation region
```

### Mitigation
- **Don't use trees** for extrapolation-heavy tasks (forecasting out-of-range)
- **Feature engineering**: Include trend/domain knowledge features
- **Combine with other models**: Hybrid approaches (e.g., linear trend + tree residuals)

---

## 5. Heteroscedasticity Detection via Residuals

### Definition
Heteroscedasticity = non-constant variance of errors across prediction values.

### Detection Using Residual Plots

**Symptom: Funnel Pattern**
```
Residuals
│
│   ●●●●     Variance ↑ with predicted ŷ
│    ●●●●●●
│     ●●●●●●●●
│      ●●●●●●●●●●
├────────────────── ŷ
```

**Quantitative Test**: Breusch-Pagan test or White test

### Impact on Tree Regressor
- Trees **naturally handle heteroscedasticity** in training (different leaves have different variances)
- **Problem**: Residuals analysis still important for:
  - Checking if model captured structure
  - Detecting unmodeled patterns
  - Validating assumptions for inference (if needed)

### If Present
- **Log-transform target**: `log(y)` stabilizes variance if errors proportional to mean
- **Weighted loss**: Use sample_weights inversely proportional to variance
- **Heteroscedastic-specific models**: Quantile regression (tree-based quantile regression)

---

## 6. Target Transformation (Log) for Skewed Targets

### Problem
- Skewed targets (e.g., house prices, income) violate symmetric error assumptions
- MSE heavily penalizes large overpredictions on skewed right distributions
- Predictions may be biased

### Solution: Log-Transform Target

```
Original: y ∈ [100, 1000000] (right-skewed)
Transformed: log(y) ∈ [2, 6] (more symmetric)
```

### Workflow
```python
# Train
y_log = np.log(y)
tree.fit(X, y_log)

# Predict
y_pred_log = tree.predict(X_test)
y_pred = np.exp(y_pred_log)  # back-transform

# Note: Now predicting geometric mean, error asymmetric
```

### Benefits
- Reduces impact of extreme values
- Makes error distribution more Gaussian
- Interpretable: Δlog(y) ≈ percentage change in y

### Caveats
- Back-transform introduces bias: E[exp(ŷ_log)] ≠ exp(E[y_log])
- **Duan's smearing** correction if unbiased predictions needed:
  ```
  ŷ = exp(ŷ_log) * (1/N Σ exp(residuals_log))
  ```
- Predictions now **geometric mean** of leaf values

### When to Use
- **Positive-only targets** (can't log zero/negative without shift)
- **Heavy-tailed distributions**: Income, prices, counts with large range

---

## 7. Multi-Output Regression

### Capability
`DecisionTreeRegressor` supports multi-output (multitarget) regression:
- **Input**: n_samples × n_features
- **Output**: n_samples × n_targets

### Behavior
- **Tree structure**: Same splits for all targets (single tree)
- **Leaf values**: Mean computed **separately** for each target in leaf
  ```
  Leaf: samples = [(x₁, [y₁₁, y₁₂]), (x₂, [y₂₁, y₂₂]), ...]
  Leaf mean target vector = [mean(y₁), mean(y₂), ...]
  ```

### Implications
- **Advantage**: Shared representation, captures correlation between targets
- **Disadvantage**: If targets have different optimal splits, single tree may not fit all well
- **No interaction terms** between outputs (each predicted independently at leaf)

### When Use
- Correlated targets (e.g., predicting latitude/longitude, multiple related metrics)
- Limited data: sharing data across targets improves estimation

### For Uncorrelated Targets
- Train **separate trees** per target (can tune individually)
- Use **MultiOutputRegressor** wrapper for independent models

---

## 8. Missing Value Handling

### sklearn Implementation
**Requires explicit handling** (no automatic imputation in tree).

### Supported Strategies
1. **Impute before training** (recommended):
   ```python
   from sklearn.impute import SimpleImputer
   X_imputed = SimpleImputer(strategy='median').fit_transform(X)
   tree.fit(X_imputed, y)
   ```

2. **Use `missing_values` parameter** (some implementations):
   - Not directly in sklearn's `DecisionTreeRegressor`
   - XGBoost/LightGBM handle missing values natively (learn optimal direction)

3. **Add missing indicator**:
   ```python
   X_with_missing_flag = np.where(np.isnan(X), -999, X)
   # Tree learns -999 as special value
   ```

### How Trees Could Handle Missing Values (conceptually)
- **Send missing down both branches**, weight by proportion
- **Learn default direction** during training (e.g., always go left if missing)
- sklearn doesn't implement this; requires custom splitting logic

### Best Practice
```
Always impute missing values before sklearn DecisionTreeRegressor:
  - Numeric: median (robust to outliers) or mean
  - Categorical: most_frequent or new category "missing"
```

---

## 9. Sensitivity to Outliers (Splits Can Isolate)

### Problem
Outliers can:
1. **Create dedicated leaves** if isolated by splits
2. **Distort split points**: Optimal split may shift toward outlier
3. **Increase leaf variance**: Outlier in leaf increases mean's SSE

### Example
```
Normal data: x ∈ [0, 50], y ∈ [0, 100]
Outlier:      x=100, y=1000

Tree split at x=50:
  Left: normal data, mean ≈ 50
  Right: just outlier, mean = 1000
  → Outlier creates its own leaf, prediction = 1000 (extreme)
```

### Detection
- **Single-sample leaves**: Leaf with 1-2 samples → possible outliers
- **Large residuals**: Residual > 3σ on validation set
- **Feature importance on outlier-related features** spiking

### Mitigation
- **Increase `min_samples_leaf`**: Forces outliers to share leaves → mean less extreme
- **Robust splitting criterion**: Use MAE instead of MSE (less sensitive to large errors)
- **Remove or cap outliers** before training (domain-dependent)
- **Winsorize target**: Clip extreme y values

### MAE vs. MSE Splitting
```
MSE split quality = Σ (y_i - mean_y)²   ← squares amplify outliers
MAE split quality = Σ |y_i - median_y|  ← linear, robust
```
**Trade-off**: MAE less sensitive to outliers but harder to optimize (non-differentiable at median).

---

## 10. Comparison to Classification Tree

| Aspect | Regression Tree | Classification Tree |
|--------|----------------|---------------------|
| **Target type** | Continuous (ℝ) | Categorical (K classes) |
| **Splitting criterion** | Variance reduction (MSE) | Gini impurity / entropy |
| **Leaf output** | Mean (or median) of y | Majority class or class probabilities |
| **Prediction** | Real number | Class label |
| **Loss function** | Squared error (L2) | Cross-entropy / misclassification |
| **Implied assumptions** | Errors ~ N(0, σ²) | Class conditional independence |
| **Handling of imbalance** | Variance-based (works) | Gini biases toward majority class |
| **Feature importance** | MSE decrease weighted | Gini decrease weighted |
| **Pruning** | Cost-complexity on SSE | Cost-complexity on deviance |
| **Uncertainty** | Interquartile range from leaf samples | Class probability distribution |

### Key Differences in Practice
1. **Regression leaves**: Predict a **number** (mean of continuous values)
2. **Classification leaves**: Predict a **class** (mode of discrete labels) or **probabilities**

3. **Regression splits**: Maximize separation of continuous values → variance homogeneity
4. **Classification splits**: Maximize class purity → Gini/information gain minimization

### Common Framework
Both optimize **impurity reduction**:
```
Impurity(node) = {
  variance(y)                for regression,
  1 - Σ_k p_k² (Gini)        for classification
}
quality(split) = impurity(parent) - weighted_mean(impurity(children))
```

---

## Additional Edge Cases

### 11. Categorical Features with Many Levels
- **Problem**: High-cardinality categoricals create many split candidates → overfitting
- **Solution**: One-hot encode (caution: dimension explosion) or target encoding (with CV)

### 12. Multicolinearity
- **Trees invariant** to monotonic transformations and correlated features
- But: Feature importance may split importance among correlated variables arbitrarily

### 13. Sparse Data (e.g., text one-hot)
- Trees handle sparsity naturally (only evaluate relevant features)
- But depth may increase if many irrelevant features

### 14. Zero-Variance / Near-Zero-Variance Features
- **Problem**: Constant feature → no split possible (or random tie-breaking)
- sklearn automatically ignores constant features (but warns on near-constant)

### 15. Data Leakage in Time Series
- **Pitfall**: Using future information in training splits (temporal ordering ignored)
- **Solution**: Use `TimeSeriesSplit` with proper ordering in cross-validation

### 16. Unbalanced Target Distribution
- **Skewed targets**: Majority of samples in narrow y-range → tree may not predict tails well
- **Solution**: Target transformation (log, Box-Cox) or stratified sampling by target bins (for CV)

### 17. Extrapolation to Unseen Feature Combinations
- **Problem**: Tree only sees feature combinations from training
- New combination → routed to leaf based on individual thresholds, may not generalize
- Ensembles (Random Forest) reduce this by averaging diverse trees

### 18. Cycling with Identical Feature Values
- **Problem**: Duplicate samples with different y values → pure leaves impossible
- **Solution**: `min_samples_leaf` ensures minimum samples; duplicate same (x, y) → deterministic

### 19. Numerical Precision in Split Selection
- **Problem**: Many identical MSE reduction values → tie-breaking arbitrary
- sklearn uses tie-breaking with `max_features` random selection if `splitter='random'`

### 20. Monotonicity Constraints (Advanced)
- **Requirement**: Predictions should increase/decrease monotonically with feature
- **sklearn**: Not natively supported (unlike XGBoost/LightGBM)
- **Workaround**: Post-processing or use monotonic constraints in other libraries

---

## Checklist: Before Using Decision Tree Regressor

- [ ] **Check target distribution**: Skewed? → consider log-transform
- [ ] **Plot residuals**: Homoscedastic? patterned? → indicates missing structure
- [ ] **Test extrapolation need**: If yes → avoid tree or use hybrid model
- [ ] **Pre-prune aggressively**: Set `max_depth`, `min_samples_leaf` before fitting
- [ ] **Use cross-validation**: Tune `ccp_alpha`, `max_depth`, `max_features`
- [ ] **Inspect feature importance**: Spikes indicate dominant predictors, possible leakage
- [ ] **Visualize tree**: (small trees) sanity check split logic
- [ ] **Compare to linear model**: If relationship linear, tree wastes capacity
- [ ] **Handle missing values**: Impute before training
- [ ] **Consider ensemble**: Random Forest or Gradient Boosting typically better performance

These edge cases highlight that while Decision Trees are simple and interpretable, they require careful tuning and awareness of their limitations in production.
