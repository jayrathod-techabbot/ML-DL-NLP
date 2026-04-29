# Logistic Regression – Edge Cases & Pitfalls

## Critical Scenarios Where Standard Metrics Fail

---

### 1. **The Accuracy Paradox**

**Scenario**: Binary classification with 98% Class 0, 2% Class 1 (highly imbalanced).

**Naive model**: Predict Class 0 always → Accuracy = 0.98.

**Problem**: Accuracy suggests excellent performance, but model is useless (never detects Class 1).

**Detection**:
```python
from sklearn.metrics import classification_report
print(classification_report(y_true, y_pred))
# Look at precision/recall for minority class
```

**Solution**: Use **F1-Score**, **Precision-Recall AUC**, or **MCC**.

---

### 2. **AUC Illusion – High AUC, Poor Precision at Operational Threshold**

**Scenario**: AUC = 0.92 suggests excellent model, but at threshold=0.5, precision=0.3, recall=0.8.

**Why it happens**:
- AUC averages across ALL thresholds
- Business operates at a single threshold (e.g., fraud detection threshold = 0.7)
- AUC doesn't reflect threshold-specific performance

**Real case**: A fraud model might rank transactions well (high AUC) but at the chosen threshold, too many false alarms overwhelm the investigations team.

**Detection**:
```python
from sklearn.metrics import precision_recall_curve
precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
# Examine metrics at your chosen threshold
idx = np.argmin(np.abs(thresholds - 0.5))
print(f"At threshold 0.5: P={precision[idx]:.3f}, R={recall[idx]:.3f}")
```

**Fix**:
- Optimize F1-score at operational threshold
- Use **Average Precision (PR-AUC)** instead of ROC-AUC
- Apply threshold-moving based on business cost

---

### 3. **Probability Calibration Failure**

**Scenario**: Logistic regression outputs probabilities that are systematically over- or under-confident.

**Symptoms**:
- Expected 90% predicted positives → only 70% actually positive
- Log Loss artificially high despite good ranking (AUC)

**Causes**:
- Feature engineering without proper regularization
- Data leakage during training
- Not using `predict_proba` correctly (e.g., using decision_function)

**Detection** – **Calibration curve**:
```python
from sklearn.calibration import calibration_curve
prob_true, prob_pred = calibration_curve(y_test, y_proba, n_bins=10)
# Plot prob_true vs prob_pred; should follow diagonal
```

**Fix**:
- **Platt Scaling** (logistic calibration) for SVMs
- **Isotonic Regression** for any model
- For LR, ensure proper regularization (C parameter)

---

### 4. **Class Weight Ignorance**

**Scenario**: Model trained on imbalanced data without `class_weight='balanced'`.

**Result**: Model biased toward majority class; high accuracy, zero recall on minority.

**Fix**:
```python
LogisticRegression(class_weight='balanced', random_state=42)
# Or set custom weights: class_weight={0:1, 1:10}
```

**Metric shift**: Monitor **balanced accuracy** instead of accuracy:
```
Balanced Accuracy = (Sensitivity + Specificity) / 2
```

---

### 5. **Data Leakage in Time-Series Split**

**Scenario**: Using `train_test_split` (random) on temporal data (e.g., fraud detection).

**Consequence**: Metrics inflated (future information leaks into training).

**Symptoms**: Perfect training metrics, terrible test metrics after deployment.

**Fix**:
```python
from sklearn.model_selection import TimeSeriesSplit
tscv = TimeSeriesSplit(n_splits=5)
# Use temporal cross-validation
```

---

### 6. **Feature Scaling Omission**

**Scenario**: Using logistic regression without feature standardization.

**Impact**:
- Coefficients non-comparable (different scales)
- L1/L2 regularization biased
- Convergence issues (slow or non-convergence)

**Detection**: Warning "ConvergenceWarning: lbfgs failed to converge"

**Fix**:
```python
from sklearn.preprocessing import StandardScaler
X_scaled = StandardScaler().fit_transform(X_train)
model.fit(X_scaled, y_train)
```

---

### 7. **Multicollinearity Distortion**

**Scenario**: Highly correlated features (e.g., "height_in_cm" and "height_in_inches").

**Effects**:
- Coefficients unstable (small data changes → large weight swings)
- Precision/recall may be okay, but feature importance uninterpretable
- Variance inflation → overfitting

**Detection**:
- Variance Inflation Factor (VIF) > 5–10 indicates multicollinearity
- Correlation matrix heatmap shows high pairwise correlations

**Fix**:
- Remove redundant features
- Use L1 regularization (Lasso) for feature selection
- Apply PCA (but loses interpretability)

---

### 8. **Non-Linear Relationships Forced Linear**

**Scenario**: True decision boundary is circular/curved, but logistic regression assumes linear.

**Symptoms**:
- Train/test accuracy plateau at ~70% despite feature engineering
- ROC curve looks okay but never reaches top-left corner
- Residuals show patterns (not random)

**Visual check**: scatter plot with decision boundary; misclusters visible.

**Fix**:
- Add polynomial features (e.g., `PolynomialFeatures(degree=2)`)
- Use non-linear models (SVM with RBF, tree-based)
- Check with residual plots

**Metric impact**: All metrics will be bounded (e.g., max accuracy 0.75), not due to noise but model bias.

---

### 9. **Threshold Optimization Bias**

**Scenario**: Choosing threshold on test set → optimistic metrics.

**Problem**: Data leakage; threshold tuning is hyperparameter optimization.

**Effect**: Metrics overestimated by 2–10% (selection bias).

**Correct approach**:
```
Train → Validation (tune threshold) → Test (final evaluation only)
```
Or use nested cross-validation.

---

### 10. **Small Sample Size – Metrics Unreliable**

**Scenario**: Test set with N=50 examples, minority class only 5 instances.

**Consequence**: Recall on minority class has huge variance (0.0 or 1.0 depending on a single sample).

**Detection**:
- Confidence interval wide: `CI = 1.96 * sqrt(p*(1-p)/N)`
- For N=5, p=0.8 → CI ≈ ±35%

**Solution**:
- Increase test set size (rule: ≥ 100 minority class instances)
- Report **confidence intervals** via bootstrapping
- Use **exact tests** (Fisher's exact) for small N

---

### 11. **Missing Value Imputation Distortion**

**Scenario**: Imputing missing values with mean/median before train-test split.

**Issue**: Information leakage (test set statistics used in training).

**Result**: Metrics optimistic; deployed model has different distribution.

**Correct pipeline**:
```python
from sklearn.pipeline import Pipeline
pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),  # fit on train only
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression())
])
pipeline.fit(X_train, y_train)
```

---

### 12. **Label Noise – Metrics Ceiling Effect**

**Scenario**: 10% of labels are wrong (human annotation error).

**Problem**: Even perfect model has ~10% error floor.

**Symptoms**:
- Test error ≈ 10% even with massive model capacity
- AUC plateaus at ~0.95 for binary classification

**Detection**:
- Cross-validation: high variance in metrics
- Learning curves: train loss can't go to zero
- Manual inspection of misclassified samples reveals label errors

**Fix**:
- Estimate noise rate → set realistic expectations
- Use noise-robust loss (e.g., label smoothing)
- Clean data if possible

---

### 13. **Covariate Shift – Distribution Drift**

**Scenario**: Training data from 2020, test data from 2023 (pandemic effects).

**Symptoms**:
- Calibration degradation over time
- Unexpected drop in precision while AUC holds
- Feature distributions differ (KS-test p < 0.05)

**Detection**:
- Population stability index (PSI)
- Two-sample Kolmogorov-Smirnov test per feature

**Mitigation**:
- Retrain periodically
- Domain adaptation techniques
- Monitor metrics in production → trigger retraining

---

### 14. **Metric Hacking – Overfitting to Evaluation Metric**

**Scenario**: Tuning model for 100 rounds to maximize F1 on validation set.

**Result**: Validation F1 = 0.95, test F1 = 0.72.

**Cause**: Hyperparameter search overfits to validation metric.

**How to avoid**:
- Hold out a final test set (never touched during development)
- Use nested cross-validation
- Limit hyperparameter search iterations

---

### 15. **Business Metric vs. Technical Metric Disconnect**

**Scenario**: Model has F1=0.85 (excellent), but business revenue drops.

**Root causes**:
- False positives cost more than assumed (e.g., customer churn: losing good customers)
- Model optimizes wrong class (e.g., predicts "not churn" but business cares about "churn")
- Latency issues: model too slow for real-time scoring

**Solution**: Define **business metric first**, then map to technical metric:
```
Business: Minimize cost = 100×FN + 10×FP
Technical: Optimize threshold to minimize expected cost
```

---

## Edge Case Checklist

Before trusting any metric:

- [ ] **Data balance checked** – Accuracy meaningful?
- [ ] **Threshold chosen** – Which trade-off (P vs. R) aligns with business?
- [ ] **Calibration verified** – Probabilities trustworthy?
- [ ] **Confidence intervals computed** – Metrics stable?
- [ ] **No data leakage** – Proper temporal/group split?
- [ ] **Features scaled** – Regularization fair?
- [ ] **Multicollinearity addressed** – Coefficients interpretable?
- [ ] **Non-linearity tested** – Linear assumption valid?
- [ ] **Small sample warning** – Metrics variance acceptable?
- [ ] **Business alignment** – Technical metric maps to KPI?

---

## Real-World Case Studies

### Case 1: Medical Diagnosis (Cancer Detection)
- **Cost of FN** (missed cancer) = extremely high (life)
- **Cost of FP** (false alarm) = moderate (additional test)
- **Metric to prioritize**: **Recall ≥ 0.99**, then optimize precision
- **Business decision**: Accept low precision to ensure no cancer missed

### Case 2: Spam Filter
- **Cost of FP** (spam in inbox) = low (user annoyance)
- **Cost of FN** (good mail as spam) = high (missed important email)
- **Metric to prioritize**: **Precision ≥ 0.95**, then optimize recall
- **Business decision**: Only flag as spam if extremely confident

### Case 3: Credit Card Fraud
- **Imbalance**: 99.9% legitimate, 0.1% fraud
- **Cost of FN** = fraud amount lost
- **Cost of FP** = customer service call
- **Metric to prioritize**: **PR-AUC** or **F2-score** (recall-weighted)
- **Threshold**: Set to catch 90% of fraud (recall=0.9)

---

## Final Pitfall: **Single Metric Obsession**

**Never** optimize a single metric in isolation.

**Always ask**:
1. **What's the business objective?** → translate to cost matrix
2. **What's the class distribution?** → choose appropriate metric
3. **Are probabilities used?** → check calibration
4. **Is the threshold fixed?** → evaluate at operational point
5. **Is there drift?** → monitor over time

**Bottom line**: Understand your metric's **failure modes** before deploying.
