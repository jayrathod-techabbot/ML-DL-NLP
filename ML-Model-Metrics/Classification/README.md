# Classification Metrics

This section covers evaluation metrics for **Classification algorithms** — models that predict discrete class labels.

---

## Core Metric Categories

### 1. **Threshold-Based Metrics** (operate at a single classification threshold)
- **Accuracy** – Overall proportion of correct predictions
- **Precision** – Positive predictive value (PPV)
- **Recall (Sensitivity)** – True positive rate (TPR)
- **F1-Score** – Harmonic mean of precision & recall
- **Specificity** – True negative rate (TNR)
- **F-beta Score** – Weighted F-score

### 2. **Probability-Based Metrics** (use predicted probabilities)
- **Log Loss** – Cross-entropy loss
- **Brier Score** – Mean squared error of probabilities
- **ROC-AUC** – Area under the ROC curve
- **PR-AUC** – Area under the Precision-Recall curve

### 3. **Threshold-Independent Metrics**
- **MCC** – Matthews correlation coefficient
- **Cohen's Kappa** – Agreement measure accounting for chance

### 4. **Multi-Class Extensions**
All binary metrics have multi-class variants:
- **Macro-average** – Unweighted mean across classes
- **Micro-average** – Global average (class-balanced)
- **Weighted-average** – Weighted by class support

---

## Metric Selection Guide

| Scenario | Primary Metric | Secondary Metrics | Why |
|----------|---------------|-------------------|-----|
| Balanced dataset | Accuracy | F1, MCC | Baseline correctness |
| Imbalanced dataset (minority critical) | Recall / F1 | Precision, PR-AUC | Don't miss positives |
| Imbalanced dataset (positive rare) | Precision | Recall, F1 | Avoid false alarms |
| Cost-sensitive (both errors matter) | F-beta | MCC | Tunable trade-off |
| Ranking tasks | ROC-AUC | PR-AUC | Order quality |
| Probabilistic calibration | Log Loss | Brier Score | Probability quality |

---

## The Confusion Matrix: Foundation of All Metrics

Every classification metric derives from the **confusion matrix**:

```
                    ACTUAL
                    Pos    Neg
PREDICTED  Pos    TP     FP
           Neg    FN     TN

Where:
TP = True Positives   (correctly predicted positive)
TN = True Negatives   (correctly predicted negative)
FP = False Positives  (false alarm)
FN = False Negatives  (missed detection)
```

**Derived quantities:**
- **Support** = TP + FN (actual positives)
- **Conditional Positives** = TP + FP (predicted positives)
- **Total** = TP + TN + FP + FN

---

## Metric Formulas & Intuition

### Accuracy
```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```
**Intuition**: "What fraction of all predictions were correct?"

**When to use**: Balanced datasets with equal cost for false positives/negatives.

**Pitfall**: Useless when classes are imbalanced (99% accuracy on 99:1 ratio = naive always-negative predictor).

---

### Precision (Positive Predictive Value)
```
Precision = TP / (TP + FP)
```
**Intuition**: "When the model predicts positive, how often is it right?"

**When to use**: False positives are costly (spam detection, legal accusations).

**Trade-off**: ↑Precision → ↓Recall (tighten threshold).

---

### Recall (Sensitivity, True Positive Rate)
```
Recall = TP / (TP + FN)
```
**Intuition**: "What fraction of actual positives did we catch?"

**When to use**: False negatives are costly (medical diagnosis, fraud, safety).

**Trade-off**: ↑Recall → ↓Precision (loosen threshold).

---

### F1-Score
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
     = Harmonic mean of P & R
```
**Intuition**: Balances precision and recall into a single score.

**When to use**: Need a single metric that penalizes extreme imbalance between P & R.

**Property**: Harmonic mean punishes large disparities more than arithmetic mean.

---

### Specificity (True Negative Rate)
```
Specificity = TN / (TN + FP)
```
**Intuition**: "When the true class is negative, how often does the model correctly identify it?"

**When to use**: Complementary to recall, especially in medical testing.

---

### ROC-AUC
The **Receiver Operating Characteristic** curve plots:
- **X-axis**: False Positive Rate (FPR) = FP / (FP + TN) = 1 - Specificity
- **Y-axis**: True Positive Rate (TPR) = Recall

**AUC interpretation**:
- 0.5 = Random guessing
- 0.7–0.8 = Acceptable
- 0.8–0.9 = Excellent
- >0.9 = Outstanding

**When to use**: Model ranking independent of threshold; balanced importance of TPR & FPR.

---

### PR-AUC (Average Precision)
Plots Precision vs. Recall. More informative than ROC-AUC when:
- Classes are highly imbalanced
- Positive class is rare

**Why**: ROC-AUC can be misleadingly high if large number of true negatives dominate.

---

### Log Loss (Cross-Entropy Loss)
```
Log Loss = - (1/N) Σ [y_i log(p_i) + (1-y_i) log(1-p_i)]
```
**Intuition**: Penalizes confident wrong predictions exponentially.

**When to use**: Models output calibrated probabilities (logistic regression, neural nets).

**Range**: [0, ∞) – lower is better, 0 = perfect certainty.

---

### Matthews Correlation Coefficient (MCC)
```
MCC = (TP×TN - FP×FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))
```
**Intuition**: Correlation coefficient between observed and predicted binary classifications.

**Range**: [-1, 1] – 1 = perfect prediction, 0 = random, -1 = inverse prediction.

**When to use**: Gold standard for balanced assessment, especially imbalanced data.

---

## Multi-Class Metric Computation

### One-vs-Rest (OvR)
Compute binary metric for each class against all others, then average.

### One-vs-One (OvO)
Compute binary metric for each pair of classes, then aggregate.

---

## Algorithm-Specific Considerations

Each classification algorithm has unique characteristics affecting metric interpretation:

| Algorithm | Metric Sensitivity | Notes |
|-----------|------------------|--------|
| Logistic Regression | Well-calibrated probabilities | Log Loss most relevant |
| Decision Tree | Overfitting prone | Validation metrics critical |
| Random Forest | Robust, less overfitting | Out-of-bag (OOB) error estimate |
| SVM | Uncalibrated probabilities | Use Platt scaling for probabilistic metrics |
| Naive Bayes | Strong independence assumption | Calibration often poor |
| KNN | Instance-based, no training | Metrics reflect choice of K |
| XGBoost | Gradient boosting | Early stopping based on validation metrics |

---

## Advanced Topics

### Cost-Sensitive Metrics
```
Weighted Accuracy = Σ (weight_i × correct_i) / Σ weight_i
```

### Business Metrics
Translate model metrics to business value:
- Revenue uplift
- Cost reduction
- Customer satisfaction

Always track both technical metrics AND business KPIs.

---

## Common Pitfalls Summary

1. **Accuracy Paradox** – Accuracy can be misleading on imbalanced data.
2. **AUC Illusion** – High AUC doesn't guarantee good precision at operational threshold.
3. **Metric Leakage** – Using test data for threshold tuning invalidates evaluation.
4. **Single-Metric Myopia** – Optimizing one metric may harm business goals.
5. **Ignoring Calibration** – Probabilities may be wrong even if rankings are good.

---

## Further Reading

- [An Introduction to Statistical Learning (ISL)](https://www.statlearning.com/)
- [Pattern Recognition and Machine Learning (Bishop)](https://www.microsoft.com/en-us/research/people/cmbishop/)
- Scikit-learn documentation: [Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
