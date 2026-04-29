# Logistic Regression – Evaluation Metrics

## Metric Definitions & Mathematical Formulas

### 1. Accuracy
```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```
**What it measures**: Overall proportion of correct predictions.

**Real-world interpretation**: If you deploy this model, what percentage of its predictions will be correct?

**Example**: Spam filter with 95% accuracy means 5% of emails are misclassified (either spam in inbox or important mail in spam).

---

### 2. Precision (Positive Predictive Value)
```
Precision = TP / (TP + FP)
```
**What it measures**: Fraction of predicted positives that are actually positive.

**Real-world interpretation**: "When the model says an email is spam, how often is it right?"

**Business impact**: High precision means fewer false alarms → better user experience, less manual review.

---

### 3. Recall (Sensitivity, True Positive Rate)
```
Recall = TP / (TP + FN)
```
**What it measures**: Fraction of actual positives correctly identified.

**Real-world interpretation**: "What percentage of actual spam emails did we catch?"

**Business impact**: High recall means fewer spam emails reach the inbox → better filtering.

---

### 4. F1-Score
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```
**What it measures**: Harmonic mean balancing precision and recall.

**Real-world interpretation**: A single number that penalizes extreme imbalance between precision and recall.

**Why harmonic mean?**: Punishes large disparities. Example: (P=1.0, R=0.1) → F1=0.18, not 0.55.

**F-beta variants**:
```
Fβ = (1+β²) × (Precision × Recall) / (β²×Precision + Recall)
```
- β < 1 → weigh precision more
- β > 1 → weigh recall more
- β = 1 → F1 (equal weight)

---

### 5. ROC-AUC (Receiver Operating Characteristic – Area Under Curve)
**ROC curve** plots TPR vs. FPR at various thresholds:
```
TPR (Recall) = TP / (TP + FN)
FPR = FP / (FP + TN)
```
**AUC interpretation**:
- **0.5** = Random classifier (diagonal line)
- **0.7–0.8** = Weak but acceptable
- **0.8–0.9** = Good
- **0.9–1.0** = Excellent

**What AUC measures**: Probability that a randomly chosen positive instance ranks higher than a randomly chosen negative one.

**Real-world use**: Compare models independently of threshold; choose operating point later.

---

### 6. PR-AUC (Precision-Recall AUC)
**PR curve** plots Precision vs. Recall.

**When PR-AUC > ROC-AUC**: Imbalanced datasets (positive class rare).

**Why**: ROC-AUC can be misleadingly high if TN is huge relative to other counts; PR-AUC focuses on the positive class.

**Average Precision (AP)**: Area under PR curve; often reported instead of PR-AUC.

---

### 7. Log Loss (Cross-Entropy Loss)
```
Log Loss = - (1/N) Σ [y_i log(p_i) + (1-y_i) log(1-p_i)]
```
Where:
- `y_i` = true label (0 or 1)
- `p_i` = predicted probability of class 1
- `N` = number of samples

**What it measures**: Penalizes confident wrong predictions heavily.

**Why log?**: Log penalty grows exponentially as probability approaches 0 for the true class.

**Example**: If true label = 1 but model predicts p=0.6 → loss = -log(0.6) ≈ 0.51; if p=0.01 → loss ≈ 4.6.

**Range**: [0, ∞); 0 = perfect certainty; higher = worse.

**When to use**: When model outputs are well-calibrated probabilities; logistic regression inherently produces probabilities.

---

### 8. Brier Score
```
Brier Score = (1/N) Σ (p_i - y_i)²
```
**What it measures**: Mean squared error of probability predictions.

**Range**: [0, 1]; 0 = perfect calibration.

**Difference from Log Loss**: Brier is MSE; Log Loss is cross-entropy. Both measure calibration, but Log Loss penalizes overconfidence more.

---

### 9. Matthews Correlation Coefficient (MCC)
```
MCC = (TP×TN - FP×FN) / sqrt( (TP+FP)(TP+FN)(TN+FP)(TN+FN) )
```
**What it measures**: Correlation between predicted and actual labels.

**Range**: [-1, 1]
- 1 = perfect prediction
- 0 = random prediction
- -1 = total disagreement

**Why MCC excels**: Balanced measure even with severe class imbalance. Unlike accuracy, it considers all four confusion matrix cells.

---

### 10. Cohen's Kappa
```
κ = (Observed Accuracy - Expected Accuracy) / (1 - Expected Accuracy)
```
**Observed Accuracy** = (TP+TN)/N
**Expected Accuracy** = Σ (row_total × col_total) / N²

**What it measures**: Agreement corrected for chance agreement.

**Interpretation**:
- κ < 0: Worse than chance
- 0–0.2: Slight agreement
- 0.2–0.4: Fair agreement
- 0.4–0.6: Moderate agreement
- 0.6–0.8: Substantial agreement
- 0.8–1.0: Almost perfect

**When to use**: Inter-rater reliability, comparing human vs. model performance.

---

## Metric Hierarchy for Logistic Regression

```
Level 1: Primary Business Metric
    ↓ mapped to
Level 2: Optimized Metric (during model selection)
    ↓ evaluated via
Level 3: Validation Metrics (threshold-dependent)
    ↓ depends on
Level 4: Threshold-Independent Metrics (AUC, Log Loss)
```

**Logistic regression special properties**:
- Produces well-calibrated probabilities → Log Loss is theoretically sound
- Linear decision boundary → Metrics interpretable in feature space
- No inherent overfitting (with regularization) → Validation metrics reliable

---

## Multi-Class Extension

For K > 2 classes, compute metrics per class (One-vs-Rest):

### Macro-averaged Precision
```
Precision_macro = (1/K) Σ (Precision_i) for i=1..K
```

### Micro-averaged Precision
```
Precision_micro = Σ TP_i / Σ (TP_i + FP_i)
```

### Weighted Precision
```
Precision_weighted = Σ (support_i × Precision_i) / Σ support_i
```
**Support_i** = number of true instances of class i.

---

## Metric Stability & Variance

### Standard Error of Accuracy
```
SE_acc = sqrt( Accuracy × (1 - Accuracy) / N )
```

**Use**: Confidence intervals for model performance.

### Bootstrap Resampling
Resample test set with replacement, compute metric distribution → 95% CI.

---

## Practical Implementation (Scikit-learn)

```python
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, log_loss,
    matthews_corrcoef, cohen_kappa_score, confusion_matrix
)

# Binary predictions
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

# Binary metrics
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)
ap = average_precision_score(y_test, y_proba)
ll = log_loss(y_test, y_proba)
mcc = matthews_corrcoef(y_test, y_pred)
kappa = cohen_kappa_score(y_test, y_pred)

# Multi-class (macro-averaged)
prec_macro = precision_score(y_test, y_pred, average='macro')
f1_weighted = f1_score(y_test, y_pred, average='weighted')
```

---

## Summary Table

| Metric | Range | Best For | Calibration Sensitive? |
|--------|-------|----------|----------------------|
| Accuracy | [0, 1] | Balanced data | No |
| Precision | [0, 1] | FP costly | No |
| Recall | [0, 1] | FN costly | No |
| F1-Score | [0, 1] | Balance P&R | No |
| ROC-AUC | [0.5, 1] | Ranking quality | No |
| PR-AUC | [0, 1] | Imbalanced data | No |
| Log Loss | [0, ∞) | Probabilistic models | Yes |
| Brier Score | [0, 1] | Probabilistic models | Yes |
| MCC | [-1, 1] | Imbalanced data | No |
| Cohen's κ | [-1, 1] | Agreement analysis | No |

---

## Next Steps

- See `ASCII_DIAGRAMS.md` for visual representations of decision boundaries and ROC/PR curves.
- See `EDGE_CASES.md` for pitfalls and when metrics fail.
- See `INTERVIEW.md` for curated interview questions.
