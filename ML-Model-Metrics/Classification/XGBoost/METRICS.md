# XGBoost Classifier Metrics & Parameters

## 1. Gradient Boosting Framework

XGBoost implements **gradient boosted decision trees** (GBDT) using an **additive model** approach. The core idea is to build trees sequentially, where each new tree corrects errors made by previous trees.

### Mathematical Formulation

Given training data {(xi, yi)} for i = 1...n, the model is:

```
ŷi = Σ(k=1 to K) fk(xi)
```

where fk is the k-th tree, K = n_estimators, and each fk maps input to a leaf weight.

**Objective function (regularized):**

```
Obj = Σ(i=1 to n) L(yi, ŷi) + Σ(k=1 to K) Ω(fk)
```

where L is the loss function and Ω is the regularization term.

---

## 2. Loss Functions

### A. Logistic Loss (Binary Classification)
Default for XGBoostClassifier. Squared error variant for probability estimation:

```
L(y, ŷ) = -[y log(p) + (1-y) log(1-p)]
where p = 1/(1 + exp(-ŷ))
```

**Why logistic?** Stable gradient and Hessian calculations. Works well with sigmoid transformation.

### B. Exponential Loss
```
L(y, ŷ) = exp(-y ŷ)
```
Used in AdaBoost variant. More sensitive to outliers.

**Trade-offs:**
- Logistic: Robust, probability-calibrated output
- Exponential: Faster convergence on clean data, but sensitive to noise

---

## 3. Regularization (L1/L2 on Leaf Weights)

XGBoost applies regularization **on leaf weights** (not feature weights like linear models):

```
Ω(f) = γT + ½λ Σ(j=1 to T) wj² + α Σ(j=1 to T) |wj|
```

Parameters:
- **gamma (γ)**: Minimum loss reduction required for a split. Complexifies tree if gain < gamma.
- **lambda (λ)**: L2 regularization on leaf weights. Smooths weights, reduces overfitting.
- **alpha (α)**: L1 regularization on leaf weights. Promotes sparsity (some weights → 0).

**Effect:**
- Higher lambda → smaller leaf values, smoother predictions
- Higher alpha → more leaf weights become zero (feature selection at tree level)
- Higher gamma → prunes splits that don't improve validation

---

## 4. Learning Rate (eta)

**eta ∈ [0, 1]**, default = 0.3

Controls step size per iteration:

```
ŷi^(k) = ŷi^(k-1) + η · fk(xi)
```

**Impact:**
- **Small eta (0.01–0.1)**: Requires more trees, but better generalization; reduces overfitting risk.
- **Large eta (0.2–0.5)**: Faster convergence, but higher overfitting; can miss optimal solution.

**Relationship with n_estimators:** Smaller eta → larger n_estimators needed. Typical grid:
```
eta = 0.01, n_estimators = 1000–5000
eta = 0.1, n_estimators = 500–1000
eta = 0.3, n_estimators = 100–300
```

---

## 5. Number of Trees (n_estimators)

**n_estimators** (or num_boost_rounds) controls model capacity.

**Practical guidance:**
- Start with 100–500, increase until validation loss plateaus
- Combine with early stopping (see below) to find optimal K automatically
- More trees = better fit but risk of overfitting without proper regularization

---

## 6. Early Stopping

**early_stopping_rounds** parameter halts training when evaluation metric doesn't improve.

**Mechanism:**
```python
model = XGBClassifier(
    n_estimators=1000,
    early_stopping_rounds=50  # Stop if no improvement in 50 rounds
)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)])
```

**Why it works:**
Monitors validation metric (e.g., AUC, logloss). If no improvement for N consecutive rounds, roll back to best iteration.

**Interaction with eval_metric:**
Stopping metric must match `eval_metric` parameter (default: binary:logistic for classifier).

---

## 7. Evaluation Metrics

### Primary Metrics for Binary Classification:

#### A. AUC (Area Under ROC Curve)
- **Range**: 0.5 (random) to 1.0 (perfect)
- **Usage**: `eval_metric='auc'` or `'logloss'` for early stopping
- **Threshold-invariant**: Good for imbalanced data
- **Calculate**: True Positive Rate vs False Positive Rate across thresholds

#### B. Logloss (Cross-Entropy)
```
LogLoss = -1/n Σ[i=1 to n] [yi log(pi) + (1-yi) log(1-pi)]
```
- Directly optimized by default objective
- Penalizes confident wrong predictions heavily
- **Lower = better**

#### C. Error Rate (Classification Error)
```
Error = (1/n) Σ[i=1 to n] I(ŷi ≠ yi)
```
- Threshold-dependent (usually 0.5 for binary)
- **Less informative** for imbalanced data

**Metric selection for early stopping:**
- **AUC**: Class imbalance robust
- **Logloss**: Probability quality, penalizes miscalibration
- **Error**: Practical business metric

---

## 8. Feature Importance Types

XGBoost calculates **three** importance types:

### A. Gain (Default: `importance_type='gain'`)
```
Gain(f) = average reduction in loss contributed by feature f across all splits
```
**Interpretation**: How much each feature improves model accuracy.
**Best for**: Identifying predictive features.

### B. Cover (`importance_type='cover'`)
```
Cover(f) = average number of samples affected by feature f's splits (weighted by hessian)
```
**Interpretation**: How many data points a feature influences.
**Best for**: Understanding feature prevalence in decision paths.

### D. Weight (`importance_type='weight'`)
```
Weight(f) = number of times feature f is used in splits
```
**Interpretation**: Raw split count. Simple but biased toward high-cardinality features.

**Scenario guide:**
- Gain → Feature selection for model building
- Cover → Dataset coverage analysis
- Weight → Debugging tree structure

**Export:**
```python
model.get_booster().get_score(importance_type='gain')
```

---

## 9. SHAP Values (Native Integration)

**SHAP (SHapley Additive exPlanations)** provides **locally accurate** and **consistent** feature attribution per prediction.

XGBoost includes native SHAP support (TreeSHAP algorithm):

```python
import shap

# Predict with SHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# Global importance
shap.summary_plot(shap_values, X_test)

# Local explanation for instance i
shap.force_plot(explainer.expected_value, shap_values[i], X_test.iloc[i])
```

**Advantages:**
- **Exact** for tree ensembles (not approximation)
- **Fast**: O(TLD) complexity vs Monte Carlo for general models
- **Consistent**: Feature importance additive

**Output dimensions:** shap_values.shape = (n_samples, n_features)

---

## 10. Class Imbalance: scale_pos_weight

**scale_pos_weight** = negative_count / positive_count

**Mechanism**: Multiplicative factor applied to gradient/hessian of positive class during tree construction.

```python
# Auto-calculate
scale_pos_weight = sum(negative) / sum(positive)

model = XGBClassifier(scale_pos_weight=scale_pos_weight)
```

**When needed:**
- **Use**: Imbalanced binary classification (pos/neg ratio > 4:1)
- **Skip**: Near-balanced or multi-class (use `class_weight` instead)

**Effect:** Positive-class errors contribute more to loss → tree structure prioritizes positive class.

**Quick check:**
```python
from sklearn.utils.class_weight import compute_class_weight
scale_pos_weight = compute_class_weight('balanced', classes=[0,1], y=y)[1]/compute_class_weight('balanced', classes=[0,1], y=y)[0]
```

---

## 11. Hyperparameter Reference Table

| Parameter | Default | Typical Range | Purpose |
|-----------|---------|---------------|---------|
| `n_estimators` | 100 | 50–1000 | Model capacity |
| `max_depth` | 6 | 3–10 | Tree complexity |
| `learning_rate` (eta) | 0.3 | 0.01–0.3 | Step size |
| `min_child_weight` | 1 | 1–10 | Minimum sum of hessian in leaf |
| `subsample` | 1.0 | 0.5–1.0 | Row sampling (stochastic) |
| `colsample_bytree` | 1.0 | 0.5–1.0 | Column sampling per tree |
| `colsample_bylevel` | 1.0 | 0.5–1.0 | Column sampling per level |
| `gamma` | 0 | 0–5 | Min loss reduction for split |
| `lambda` (reg_lambda) | 1 | 0–10 | L2 leaf regularization |
| `alpha` (reg_alpha) | 0 | 0–10 | L1 leaf regularization |
| `scale_pos_weight` | 1.0 | neg/pos | Class imbalance handling |

---

## 12. Practical Recommendations

1. **Start simple**: max_depth=6, eta=0.3, n_estimators=100, no regularization
2. **Tune eta first**: Smaller eta → more trees; find eta that allows reasonable n_estimators
3. **Add regularization**: Increase gamma/lambda/alpha if overfitting
4. **Use early stopping**: Always split off validation set; monitor AUC or logloss
5. **Imbalance**: Set scale_pos_weight; don't oversample with XGBoost (native support preferred)
6. **Feature importance**: Always check gain > cover > weight for actual predictive power
7. **Interpretability**: Use SHAP for threshold-specific explanations
8. **Speed**: Enable `tree_method='hist'` for large datasets; GPU with `tree_method='gpu_hist'` if available

---

## 13. Common Pitfalls Summary

| Issue | Symptom | Fix |
|-------|---------|-----|
| Overfitting | High train AUC, low test AUC | Increase regularization, lower max_depth, use early stopping |
| Underfitting | Both train & test AUC low | Increase n_estimators, reduce regularization |
| Slow convergence | n_estimators too high | Increase learning rate or reduce max_depth |
| Imbalance metrics poor | F1/precision/recall low | Adjust scale_pos_weight, tune classification threshold |
| Uncalibrated probabilities | Logloss high despite good AUC | Use CalibratedClassifierCV or Platt scaling |
| Feature importance misleading | High-weight features irrelevant | Switch from weight → gain importance, use SHAP |

---

*Files: METRICS.md, ASCII_DIAGRAMS.md, EDGE_CASES.md, INTERVIEW.md*