# XGBoost Regressor – Evaluation Metrics

## Metric Definitions & Mathematical Formulas

### Overview

XGBoost (eXtreme Gradient Boosting) for regression uses **gradient boosting** – an ensemble method that builds trees sequentially, each correcting residuals of previous trees.

**Core principle**: Additive model where each new tree `f_t(x)` minimizes the regularized loss of the ensemble.

---

### 1. Objective Function (Regularized Loss)

```
Obj(θ) = L(θ) + Ω(θ)
```

Where:
- `L` = training loss (e.g., squared error, absolute error)
- `Ω` = regularization term (controls model complexity)

For regression with squared error:

```
Obj = Σᵢ l(y_i, ŷ_i) + Σₖ Ω(f_k)
```

where:
- `ŷ_i^(t) = ŷ_i^(t-1) + f_t(x_i)` (additive training)
- `Ω(f) = γ·T + ½·λ·||w||²`
  - `γ`: min loss reduction required for split (min_split_loss)
  - `T`: number of leaves
  - `λ`: L2 regularization on leaf weights
  - `w`: leaf weight values

---

### 2. Loss Functions for Regression

#### a) Squared Error (reg:linear, reg:squarederror)
```
l(y, ŷ) = (y - ŷ)²
```
**Properties**:
- Equivalently minimizes MSE.
- Differentiable, convex.
- Sensitive to outliers (squared penalty).
- Default for regression.

#### b) Absolute Error (reg:absoluteerror, reg:mae)
```
l(y, ŷ) = |y - ŷ|
```
**Properties**:
- Robust to outliers.
- Not differentiable at 0 (subgradient used).
- Estimates conditional median.

#### c) Huber Loss (reg:pseudohubererror)
```
l(y, ŷ) = {
  0.5 × (y - ŷ)²                 if |y - ŷ| ≤ δ
  δ × (|y - ŷ| - 0.5 × δ)        otherwise
}
```
**Properties**:
- Quadratic for small residuals, linear for large.
- Tunable robustness parameter `δ`.
- Good compromise between MSE and MAE.

#### d) Quantile Loss (reg:quantileerror)
```
l(y, ŷ) = {
  τ × (y - ŷ)   if y ≥ ŷ
  (τ-1) × (y - ŷ) if y < ŷ
}
```
**Properties**:
- Produces prediction intervals (e.g., τ=0.9 for 90th percentile).
- Asymmetric penalty for under/over-prediction.

---

### 3. Second-Order Gradient Boosting

XGBoost uses **Newton boosting** (2nd-order approximation):

At iteration t, define:
```
g_i = ∂_{ŷ^(t-1)} l(y_i, ŷ_i^(t-1))   (gradient)
h_i = ∂²_{ŷ^(t-1)} l(y_i, ŷ_i^(t-1))  (Hessian)
```

For squared error: `g_i = ŷ_i - y_i = -residual_i`, `h_i = 1`.

**Optimal leaf weight** for leaf `j`:
```
w_j* = - (Σ_{i∈I_j} g_i) / (Σ_{i∈I_j} h_i + λ)
```
where `I_j` = samples in leaf j, `λ` = L2 regularization on leaf weights.

**Split gain** (information gain):
```
Gain = ½ [ (Σ_{L} g)² / (Σ_{L} h + λ) + (Σ_{R} g)² / (Σ_{R} h + λ) - (Σ_{parent} g)² / (Σ_{parent} h + λ) ] - γ
```
Split chosen to maximize gain.

---

### 4. Evaluation Metrics for XGBoost Regressor

#### Primary Training Metrics

**RMSE (Root Mean Squared Error)**:
```
RMSE = √( (1/n) Σ (y_i - ŷ_i)² )
```
- Default metric in `eval_metric='rmse'`.
- Sensitive to outliers.
- Same units as target.

**MAE (Mean Absolute Error)**:
```
MAE = (1/n) Σ |y_i - ŷ_i|
```
- More robust.
- Use `eval_metric='mae'`.

**R² (Coefficient of Determination)**:
```
R² = 1 - (Σ (y_i - ŷ_i)²) / (Σ (y_i - ȳ)²)
```
- Scale-invariant.
- 1 = perfect, 0 = baseline (mean), <0 = terrible.

**RMSLE (Root Mean Squared Log Error)**:
```
RMSLE = √( (1/n) Σ (log(1+y_i) - log(1+ŷ_i))² )
```
- Penalizes relative errors.
- Useful when target spans orders of magnitude.

**Quantile Loss** (`reg:quantileerror`):
```
QL = (1/n) Σ [ τ·max(0, y-ŷ) + (1-τ)·max(0, ŷ-y) ]
```
→ gives τ-quantile predictions.

---

### 5. Feature Importance in XGBoost

Three types:

**a) Gain** (default, most reliable):
```
Importance_f = Σ_{splits on f} (Gain from that split) / Σ all gains
```
**Meaning**: Total improvement in objective brought by feature.

**b) Cover**:
```
Importance_f = Σ_{splits on f} (Number of samples affected) / Σ all covers
```
**Meaning**: How many samples were split by this feature.

**c) Weight** (frequency):
```
Importance_f = (# times feature used in splits) / total splits
```
**Meaning**: Raw count of feature usage.

**Recommendation**: Use **Gain** for feature importance (reflects predictive contribution).

---

### 6. Model Selection Metrics

**Cross-Validation Metrics**:
```python
import xgboost as xgb
params = {'max_depth': 4, 'eta': 0.1, 'objective': 'reg:squarederror'}
cv_results = xgb.cv(
    params, dtrain, num_boost_round=1000,
    metrics='rmse', early_stopping_rounds=20,
    seed=42, nfold=5
)
```
- Returns train/test RMSE for each iteration.
- Choose `n_estimators` = iteration with minimum test error.
- Avoid overfitting by early stopping.

**Learning Curve Monitoring**:
```
Iteration:   10    20    30    40    50
Train RMSE: 2.45  1.89  1.42  1.15  0.95  (↓ steadily)
Test RMSE:  2.38  1.82  1.55  1.68  2.01  (↓ then ↑) → overfit after 30
```

---

### 7. Hyperparameter Effects on Metrics

| Parameter | Effect on Metric | Tuning Strategy |
|-----------|-----------------|-----------------|
| `eta` (learning rate) | Lower → less overfitting, needs more rounds | 0.01–0.3; lower with more `n_estimators` |
| `max_depth` | Deeper → ↓ bias, ↑ variance | 3–10; tune via CV |
| `min_child_weight` | Larger → ↓ variance (prunes) | 1–10; higher for noisy data |
| `subsample` | Row sampling → ↓ variance | 0.6–0.9; prevents overfit |
| `colsample_bytree` | Column sampling per tree | 0.6–0.9; decorrelates trees |
| `lambda` (L2) | Smooths leaf weights | 1–10; default 1 |
| `alpha` (L1) | Sparsifies leaf weights | 0–10; default 0 |
| `gamma` | Min loss reduction to split | 0–5; conservative splits |

---

### 8. Early Stopping Metric

**Strategy**:
```python
model = xgb.XGBRegressor(
    n_estimators=1000,
    early_stopping_rounds=20,
    eval_metric='rmse'
)
model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=False
)
```
- Stop if validation RMSE doesn't improve for 20 rounds.
- Final model = best iteration (not last).

**Why**: Prevents overfitting; saves time.

---

### 9. Metric Stability Across Folds

When using CV:
- **Mean ± Std** across folds indicates stability.
- High std → model sensitive to data splits → more data needed or simpler model.

Example:
```
Fold RMSE: [2.1, 2.3, 1.9, 2.4, 2.0]
Mean RMSE: 2.14 ± 0.19  (stable)
```

---

### 10. Practical Implementation (Scikit-learn API)

```python
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score

# Define model
model = xgb.XGBRegressor(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    reg_alpha=0.0,
    random_state=42
)

# Train with early stopping
model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    eval_metric='rmse',
    early_stopping_rounds=10,
    verbose=False
)

# Predict
y_pred = model.predict(X_test)

# Metrics
rmse = mean_squared_error(y_test, y_pred, squared=False)
r2 = r2_score(y_test, y_pred)
print(f"RMSE: {rmse:.4f}, R²: {r2:.4f}")

# Feature importance
importance = model.feature_importances_  # gain-based
```

---

## Comparison to Random Forest Regressor

| Aspect | XGBoost | Random Forest |
|--------|---------|--------------|
| Training | Sequential (boosting) | Parallel (bagging) |
| Bias | Lower (focuses on residuals) | Higher (full trees) |
| Variance | Low (shrinkage + averaging) | Moderate (averaging) |
| Overfitting | Possible if too many rounds | Less (many deep trees) |
| Speed | Slower (sequential) | Faster (parallel) |
| Hyperparams | More (eta, gamma, etc.) | Fewer (n_estimators, max_features) |
| Performance | Often best | Good baseline |

---

## Summary Table

| Metric | Formula | Lower/↑ | Robust to Outliers? |
|--------|---------|---------|-------------------|
| MSE | Σ e²/n | ↓ | No |
| RMSE | √MSE | ↓ | No |
| MAE | Σ |e|/n | ↓ | Yes |
| R² | 1 - RSS/TSS | ↑ | Moderate |
| RMSLE | √(Σ (log diff)²/n) | ↓ | Yes (log transform) |
| Quantile Loss | τ-based | ↓ | Yes (asymmetric) |

---

## Next Steps

- See `ASCII_DIAGRAMS.md` for visual explanations of boosting mechanics.
- See `EDGE_CASES.md` for pitfalls and debugging strategies.
- See `INTERVIEW.md` for interview preparation.