# Naive Bayes – Evaluation Metrics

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

**Naive Bayes caveat**: NB tends to produce **poor probability estimates** (overconfident), so ROC-AUC may be optimistic compared to actual probability quality.

**Real-world use**: Compare models independently of threshold; choose operating point later.

---

### 6. PR-AUC (Precision-Recall AUC)
**PR curve** plots Precision vs. Recall.

**When PR-AUC > ROC-AUC**: Imbalanced datasets (positive class rare).

**Why**: ROC-AUC can be misleadingly high if TN is huge relative to other counts; PR-AUC focuses on the positive class.

**Average Precision (AP)**: Area under PR curve; often reported instead of PR-AUC.

**Multinomial NB for text**: PR-AUC particularly useful since text classification often has class imbalance.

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

**Naive Bayes calibration issue**: NB probabilities are often **overconfident** (poorly calibrated), leading to higher log loss than expected from AUC.

**Example**: If true label = 1 but model predicts p=0.6 → loss = -log(0.6) ≈ 0.51; if p=0.01 → loss ≈ 4.6.

**Range**: [0, ∞); 0 = perfect certainty; higher = worse.

---

### 8. Brier Score
```
Brier Score = (1/N) Σ (p_i - y_i)²
```
**What it measures**: Mean squared error of probability predictions.

**Range**: [0, 1]; 0 = perfect calibration.

**Difference from Log Loss**: Brier is MSE; Log Loss is cross-entropy. Both measure calibration, but Log Loss penalizes overconfidence more.

**Naive Bayes**: Typically has higher Brier score than logistic regression due to overconfident predictions.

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

## Generative vs. Discriminative Model Metrics

### Generative Model Properties (Naive Bayes)
```
P(y|x) = P(x|y) × P(y) / P(x)  [Bayes Theorem]
```
- **Learns joint distribution** P(x, y) or class-conditional P(x|y) and prior P(y)
- **Explicit probability model**: Assumes feature distribution (Gaussian, Multinomial, Bernoulli)
- **Metrics affected**: 
  - Probability estimates often **poorly calibrated** (overconfident)
  - Works well even with small training data
  - Robust to irrelevant features (unlike discriminative models)

### Discriminative Model Properties (Logistic Regression)
```
P(y|x) = σ(w·x + b)  [Directly models decision boundary]
```
- **Learns P(y|x) directly** without modeling feature distribution
- **Better probability calibration** typically
- **Metrics**: Generally better log loss and Brier score

---

## MAP Estimation vs. MLE

### Maximum Likelihood Estimation (MLE)
```
θ_MLE = argmax P(D|θ) = argmax Π P(x_i, y_i | θ)
```
- Finds parameters that maximize likelihood of observed data
- **Zero probability problem**: If a feature value never appears with a class in training → P(feature|class) = 0 → entire probability becomes 0

### Maximum A Posteriori (MAP) Estimation
```
θ_MAP = argmax P(θ|D) = argmax P(D|θ) × P(θ)
```
- Incorporates **prior** P(θ) on parameters
- **Laplace smoothing** is a form of MAP with Dirichlet prior
- **Multinomial NB**: Add-α smoothing (typically α=1 for Laplace) prevents zero probabilities

---

## Log Probability for Numerical Stability

### The Problem
```
P(y|x) = P(x|y) × P(y) / P(x)
        = P(y) × Π P(x_j|y) / P(x)
```
- Multiplying many small probabilities → **underflow** (below floating-point precision)
- Example: 100 features each with P ≈ 0.1 → 0.1^100 = 10^(-100) → underflow to 0

### The Solution: Log Probabilities
```
log P(y|x) = log P(y) + Σ log P(x_j|y) - log P(x)
```
**Benefits**:
1. **Numerical stability**: Addition instead of multiplication
2. **No underflow**: Logarithms of small numbers are manageable negative numbers
3. **Monotonic**: argmax P(y|x) = argmax log P(y|x)

**Implementation (sklearn)**:
```python
# Naive Bayes internally uses log probabilities
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB

model = MultinomialNB()
model.fit(X_train, y_train)

# Predict log probabilities
log_proba = model.predict_log_proba(X_test)  # log P(y|x)
proba = model.predict_proba(X_test)           # P(y|x)
```

---

## Zero Probability Problem & Laplace Smoothing

### The Problem
```
P(word|spam) = count(word, spam) / count(total words, spam)
```
- If "bitcoin" appears 0 times in spam training set → P("bitcoin"|spam) = 0
- Then P(spam|"bitcoin") ∝ 0 × ... = 0 (regardless of other evidence)

### Laplace Smoothing (Add-1 Smoothing)
```
P_smoothed(word|c) = (count(word, c) + α) / (count(total words, c) + α × V)
```
Where:
- `α` = smoothing parameter (typically 1 for Laplace, 0.5 for Jeffreys)
- `V` = vocabulary size (number of unique words)

**Effect**:
- No probability is exactly zero
- Adds α to each count, then normalizes
- α → 0: approaches MLE (can have zeros)
- α → ∞: uniform distribution (all words equally likely)

**MAP interpretation**: Laplace smoothing = Dirichlet prior with concentration parameter α on multinomial counts.

**Implementation**:
```python
from sklearn.naive_bayes import MultinomialNB

# alpha=1.0 is Laplace smoothing (default)
model = MultinomialNB(alpha=1.0, fit_prior=True)
model.fit(X_train, y_train)

# alpha=0.0: no smoothing (MLE) - may cause zero probabilities
# alpha=0.01: small smoothing
# alpha=10.0: heavy smoothing (more uniform)
```

---

## Calibration Characteristics of Naive Bayes

### Overconfidence Problem
Naive Bayes tends to produce **overconfident probability estimates**.

**Why?**
1. **Independence assumption violation**: Features are often correlated, but NB assumes independence
2. **Strong prior**: MAP with Dirichlet prior biases probabilities away from 0 and 1
3. **Generative modeling**: Optimizes joint likelihood, not probability calibration

**Symptoms**:
- Reliability diagram shows points **below diagonal** (overconfident)
- Expected 90% predicted positives → only 70% actually positive
- High AUC (~0.9) but poor log loss

**Detection – Calibration Curve**:
```python
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt

proba = model.predict_proba(X_test)[:, 1]
prob_true, prob_pred = calibration_curve(y_test, proba, n_bins=10)

plt.plot(prob_pred, prob_true, 's-', label='Naive Bayes')
plt.plot([0, 1], [0, 1], 'k--', label='Perfectly calibrated')
plt.xlabel('Mean predicted probability')
plt.ylabel('Fraction of positives')
plt.legend()
plt.show()
```

**Comparison**:
| Model | Calibration | Log Loss | Use Case |
|-------|-------------|----------|----------|
| Logistic Regression | Well-calibrated | Low | When probabilities needed |
| Naive Bayes | Overconfident | Higher | Ranking, text classification |
| Naive Bayes + calibration | Improved | Lower | After Platt/isotonic |

**Fix**:
```python
from sklearn.calibration import CalibratedClassifierCV

# Calibrate NB probabilities
calibrated_nb = CalibratedClassifierCV(
    base_estimator=MultinomialNB(alpha=1.0),
    method='sigmoid',  # Platt scaling
    cv=5
)
calibrated_nb.fit(X_train, y_train)
```

---

## Text Classification Metrics (Multinomial NB)

### Specialized Metrics for Text

#### 1. Macro-Averaged Metrics (Per-Class)
```python
from sklearn.metrics import precision_score, recall_score, f1_score

# Treat each class equally (even if imbalanced)
precision_macro = precision_score(y_test, y_pred, average='macro')
recall_macro = recall_score(y_test, y_pred, average='macro')
f1_macro = f1_score(y_test, y_pred, average='macro')
```

#### 2. Micro-Averaged Metrics (Global)
```python
# Aggregate contributions across all classes
precision_micro = precision_score(y_test, y_pred, average='micro')
recall_micro = recall_score(y_test, y_pred, average='micro')
f1_micro = f1_score(y_test, y_pred, average='micro')
```

#### 3. Weighted Metrics (By Support)
```python
# Weight by class frequency (accounts for imbalance)
precision_weighted = precision_score(y_test, y_pred, average='weighted')
recall_weighted = recall_score(y_test, y_pred, average='weighted')
f1_weighted = f1_score(y_test, y_pred, average='weighted')
```

### Top-K Accuracy for Text Classification
```python
# Evaluate if true label is in top-k predictions
def top_k_accuracy(y_true, proba, k=3):
    top_k_pred = np.argsort(proba, axis=1)[:, -k:]
    return np.mean([y_true[i] in top_k_pred[i] for i in range(len(y_true))])

# Example: Multi-class text classification
proba = model.predict_proba(X_test)
top_3_acc = top_k_accuracy(y_test, proba, k=3)  # 76% if true label in top 3
```

---

## Independence Assumption Violation Impact

### The Naive Assumption
```
P(x_1, x_2, ..., x_n | y) = Π P(x_j | y)  [Assumes conditional independence]
```

### When Features ARE Correlated
**Impact on metrics**:
1. **Probability estimates distorted**: P(y|x) calculations incorrect
2. **Rankings often preserved**: AUC may still be good (decision boundary still reasonable)
3. **Overconfidence amplified**: Correlated features effectively "double-count" evidence

**Example**:
- Spam classification: "buy" and "now" are correlated
- NB treats them as independent → counts "buy now" as twice the evidence
- Result: Overconfident prediction (P(spam|x) too high)

**Empirical finding**:
- **AUC/Accuracy**: Often still good (ranking preserved despite independence violation)
- **Probability calibration**: Poor (overconfident)
- **Log loss**: Worse than discriminative models

**When violation hurts most**:
- **Highly correlated features** (e.g., redundant sensors)
- **Few training samples** (model can't average out violations)
- **When probabilities matter** (not just rankings)

**When it's okay**:
- **Text classification** (words naturally correlated, but NB still works well)
- **High-dimensional sparse data** (most feature pairs never co-occur)
- **When only ranking matters** (AUC, not probability)

---

## Variant-Specific Metrics

### Gaussian Naive Bayes
```
P(x_j | y) = N(x_j; μ_{y,j}, σ²_{y,j})
```
**Metrics considerations**:
- Works for **continuous features**
- Assumes **Gaussian likelihood** → metrics sensitive to non-Gaussian distributions
- **Skewed features** → poor likelihood fit → worse accuracy
- **Outliers** → μ and σ distorted → worse metrics

**Diagnostic**: Plot feature distributions per class; check Gaussian assumption.

### Multinomial Naive Bayes
```
P(x | y) = Multinomial(x; n, p_y)
```
**Metrics considerations**:
- Best for **count data** (text with word frequencies)
- **Sparse data** (text) → works well (zeros handled naturally)
- **Feature scaling**: Don't use TF-IDF with Multinomial NB (breaks multinomial assumption); use integer counts
- **Smoothing critical**: α parameter affects metrics significantly

**Optimal α selection**:
```python
from sklearn.model_selection import GridSearchCV

param_grid = {'alpha': [0.1, 0.5, 1.0, 2.0, 5.0]}
grid = GridSearchCV(MultinomialNB(), param_grid, cv=5, scoring='f1_macro')
grid.fit(X_train, y_train)
best_alpha = grid.best_params_['alpha']  # Often 0.1-1.0 for text
```

### Bernoulli Naive Bayes
```
P(x_j | y) = Bernoulli(x_j; p_{y,j})
```
**Metrics considerations**:
- Binary features only (0/1, present/absent)
- **Bernoulli vs. Multinomial**: Bernoulli ignores frequency (only presence); Multinomial uses counts
- **Document length**: Bernoulli treats all documents equally regardless of length
- **Short documents**: Bernoulli may outperform Multinomial

**When to use Bernoulli**:
- Binary bag-of-words (word presence only)
- Very short texts (tweets, SMS)
- When word frequency doesn't matter

---

## Metric Hierarchy for Naive Bayes

```
Level 1: Primary Business Metric (depends on application)
    ↓ mapped to
Level 2: Optimized Metric (during model selection)
    ↓ evaluated via
Level 3: Validation Metrics (threshold-dependent)
    ↓ depends on
Level 4: Threshold-Independent Metrics (AUC, Log Loss)
```

**Naive Bayes special properties**:
- **Fast training and inference** → Good for large-scale text classification
- **Overconfident probabilities** → Log loss less meaningful; prefer AUC
- **Independence assumption** → Metrics may be good even when assumption violated
- **Small training data** → Often outperforms complex models (e.g., SVM, neural nets)

---

## Practical Implementation (Scikit-learn)

```python
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, log_loss,
    matthews_corrcoef, cohen_kappa_score, confusion_matrix,
    classification_report, brier_score_loss
)

# Gaussian NB (continuous features)
gnb = GaussianNB()
gnb.fit(X_train, y_train)
y_pred_gnb = gnb.predict(X_test)
y_proba_gnb = gnb.predict_proba(X_test)[:, 1]

# Multinomial NB (count data, text)
mnb = MultinomialNB(alpha=1.0)  # Laplace smoothing
mnb.fit(X_train_counts, y_train)
y_pred_mnb = mnb.predict(X_test_counts)
y_proba_mnb = mnb.predict_proba(X_test_counts)[:, 1]

# Bernoulli NB (binary features)
bnb = BernoulliNB(alpha=1.0)
bnb.fit(X_train_binary, y_train)
y_pred_bnb = bnb.predict(X_test_binary)
y_proba_bnb = bnb.predict_proba(X_test_binary)[:, 1]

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
brier = brier_score_loss(y_test, y_proba)

print(f"Accuracy: {acc:.3f}")
print(f"Precision: {prec:.3f}")
print(f"Recall: {rec:.3f}")
print(f"F1-score: {f1:.3f}")
print(f"ROC-AUC: {auc:.3f}")
print(f"PR-AUC (AP): {ap:.3f}")
print(f"Log Loss: {ll:.3f}")
print(f"MCC: {mcc:.3f}")
print(f"Cohen's Kappa: {kappa:.3f}")
print(f"Brier Score: {brier:.3f}")
```

---

## Summary Table

| Metric | Range | Best For | Affected by Independence Assumption? | NB Calibration? |
|--------|-------|----------|--------------------------------------|-----------------|
| Accuracy | [0, 1] | Balanced data | No | N/A |
| Precision | [0, 1] | FP costly | No | N/A |
| Recall | [0, 1] | FN costly | No | N/A |
| F1-Score | [0, 1] | Balance P&R | No | N/A |
| ROC-AUC | [0.5, 1] | Ranking quality | Sometimes (if correlation affects ranking) | No (but AUC may be optimistic) |
| PR-AUC | [0, 1] | Imbalanced data, text | Same as ROC-AUC | No |
| Log Loss | [0, ∞) | Probabilistic models | Yes (distorted probabilities) | Poor (overconfident) |
| Brier Score | [0, 1] | Probabilistic models | Yes | Poor |
| MCC | [-1, 1] | Imbalanced data | No | N/A |
| Cohen's κ | [-1, 1] | Agreement analysis | No | N/A |

---

## Next Steps

- See `ASCII_DIAGRAMS.md` for visual representations of Bayes theorem, likelihoods, and decision boundaries.
- See `EDGE_CASES.md` for pitfalls and when Naive Bayes fails.
- See `INTERVIEW.md` for curated interview questions.
