# XGBoost Regressor – Evaluation Metrics

XGBoost (eXtreme Gradient Boosting) for regression uses gradient boosting with second-order optimization and strong regularization.

---

## Core Concepts

**Additive model**: ŷ = initial + Σ f_t(x), where each f_t is a regression tree.

**Objective**: Minimize regularized loss:
```
Obj = Σᵢ loss(y_i, ŷ_i) + Σₖ Ω(f_k)
```
where `Ω(f) = γ·T + ½·λ·||w||²`.

**Key strength**: Combines low bias (sequential error correction) with low variance (shrinkage + averaging).

---

## Metric Categories

**Loss functions**:
- Squared error (MSE) – default
- Absolute error (MAE) – robust
- Huber – robust compromise
- Quantile – prediction intervals

**Evaluation metrics**:
- RMSE, MAE – error magnitude
- R² – variance explained
- RMSLE – percentage-scale errors

**Feature importance**:
- Gain (optimal)
- Cover
- Weight

---

## When to Use XGBoost Regressor

✓ **Large tabular datasets** (1K–1M rows)
✓ **Mixed feature types** (numeric + categorical encoded)
✓ **Non-linear relationships**
✓ **Need top accuracy** (Kaggle competitions, business-critical)
✓ **Can afford tuning** (hyperparameter optimization)

✗ **Avoid when**: Real-time ultra-low latency (use linear); very small data (<100 samples); non-tabular (images, text).

---

## Algorithm-Specific Considerations

| Aspect | Detail |
|--------|--------|
| **Base learner** | Regression tree (CART) |
| **Boosting type** | Gradient boosting with Newton updates |
| **Handles missing** | Yes (learned default direction) |
| **Categorical support** | No (must encode) |
| **Multi-output** | No (use wrapper) |
| **Probabilistic output** | No (point estimates only) |
| **Extrapolation** | No (piecewise constant) |
| **Parallel training** | Yes (per-tree parallelism) |
| **GPU support** | Yes |

---

## Hyperparameter Impact Summary

| Parameter | Purpose | Typical Value |
|-----------|---------|---------------|
| `n_estimators` | Number of trees | 100–1000 (use early stopping) |
| `max_depth` | Tree depth | 3–10 |
| `learning_rate` | Shrinkage per tree | 0.01–0.3 |
| `subsample` | Row subsample ratio | 0.6–1.0 |
| `colsample_bytree` | Column subsample | 0.6–1.0 |
| `min_child_weight` | Minimum leaf weight | 1–10 |
| `gamma` | Min loss reduction for split | 0–5 |
| `reg_lambda` | L2 leaf weight penalty | 1–10 |
| `reg_alpha` | L1 leaf weight penalty | 0–10 |

---

## Practical Workflow

```python
# 1. Define model with broad n_estimators上限
model = XGBRegressor(
    n_estimators=1000,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42
)

# 2. Train with early stopping
model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    eval_metric='rmse',
    early_stopping_rounds=50,
    verbose=False
)

# 3. Best iteration
print(f"Best iteration: {model.best_iteration}")

# 4. Evaluate
y_pred = model.predict(X_test)
rmse = mean_squared_error(y_test, y_pred, squared=False)
r2 = r2_score(y_test, y_pred)
```

---

## Related Files

- **METRICS.md** – Full mathematical formulas and derivations
- **ASCII_DIAGRAMS.md** – Visual explanations of boosting mechanics
- **EDGE_CASES.md** – Pitfalls, gotchas, and debugging strategies
- **INTERVIEW.md** – 30 curated interview questions

---

**Bottom line**: XGBoost regression is often the **best first choice** for tabular regression problems due to its accuracy, speed, and robustness with proper tuning.
