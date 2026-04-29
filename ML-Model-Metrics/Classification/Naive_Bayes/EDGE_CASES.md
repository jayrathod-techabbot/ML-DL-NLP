# Naive Bayes – Edge Cases & Pitfalls

## Critical Scenarios Where Standard Metrics Fail

---

### 1. **Independence Assumption Violation – The Core "Naive" Problem**

**Scenario**: Features are highly correlated (e.g., "buy" and "now" in spam detection co-occur frequently), but NB assumes conditional independence given class.

**What happens**:
```
True: P(x₁, x₂|y) ≠ P(x₁|y) × P(x₂|y)
NB assumes: P(x₁, x₂|y) = P(x₁|y) × P(x₂|y)  ← WRONG if correlated
```

**Consequences**:
1. **Probability estimates distorted**: Evidence "double-counted" → overconfident predictions
2. **Rankings often preserved**: AUC may still be good (decision boundary reasonable)
3. **Calibration worsened**: Probabilities further from true frequencies

**Detection**:
```python
# Check feature correlation within each class
import numpy as np
from scipy.stats import pearsonr

for cls in np.unique(y_train):
    X_cls = X_train[y_train == cls]
    corr_matrix = np.corrcoef(X_cls.T)
    # High off-diagonal values indicate correlation
    np.fill_diagonal(corr_matrix, 0)
    if np.any(np.abs(corr_matrix) > 0.7):
        print(f"Class {cls}: High correlation detected!")
```

**Real-world example**:
```
Email: "buy now cheap"
- "buy" and "now" correlated (often appear together)
- NB treats as independent: P(spam|email) = P(buy|spam) × P(now|spam) × P(cheap|spam)
- True probability < product (correlation means less additional evidence)
- Result: Overconfident P(spam|email) > actual
```

**Mitigation**:
- **Accept it**: NB often works well despite violation (especially text)
- **Feature selection**: Remove highly correlated features
- **Use discriminative model**: Logistic regression doesn't assume independence
- **Transform features**: PCA to decorrelate (but loses interpretability)

---

### 2. **Zero Probability Problem (The "Unseen Feature" Catastrophe)**

**Scenario**: A word never appears in spam training examples, but appears in a test email.

**Without smoothing**:
```
P("bitcoin"|spam) = 0 / N_spam = 0
P(spam|"bitcoin deal") ∝ P(spam) × 0 × P("deal"|spam) = 0
→ Entire probability becomes 0 regardless of other strong evidence!
```

**Consequence**: Model fails completely on any unseen feature combination.

**Detection**:
```python
# Check for zero probabilities in likelihoods
import numpy as np

# For Multinomial NB
feature_counts = model.feature_count_  # shape: (n_classes, n_features)
zero_features = np.sum(feature_counts == 0, axis=0)
if np.any(zero_features > 0):
    print(f"Features never seen in some classes: {np.sum(zero_features > 0)}")

# Check if predictions have zero probability
proba = model.predict_proba(X_test)
if np.any(proba == 0):
    print("Zero probability predictions detected!")
```

**Fix – Laplace Smoothing**:
```python
from sklearn.naive_bayes import MultinomialNB

# alpha=1.0: Laplace smoothing (default, prevents zeros)
# alpha=0.0: No smoothing (MLE, dangerous!)
# alpha < 1.0: Less smoothing
# alpha > 1.0: More smoothing (more uniform)

model = MultinomialNB(alpha=1.0)  # Standard Laplace smoothing
model.fit(X_train, y_train)
```

**Choosing α**:
- **α = 1.0**: Laplace smoothing (add 1)
- **α = 0.5**: Jeffreys smoothing (add 0.5, better for small data)
- **α → 0**: Approaches MLE (can have zeros)
- **α → ∞**: Uniform distribution (all features equal)

**Optimal α selection**:
```python
from sklearn.model_selection import GridSearchCV

param_grid = {'alpha': [0.01, 0.1, 0.5, 1.0, 2.0, 5.0]}
grid = GridSearchCV(MultinomialNB(), param_grid, cv=5, scoring='f1_macro')
grid.fit(X_train, y_train)
print(f"Best alpha: {grid.best_params_['alpha']}")
```

---

### 3. **Probability Calibration Issues – Overconfidence**

**Scenario**: Naive Bayes produces probabilities that are systematically overconfident.

**Symptoms**:
- Expected 90% predicted positives → only 70% actually positive
- Reliability diagram shows points below diagonal
- High AUC (~0.9) but poor log loss

**Why NB is overconfident**:
1. **Independence assumption**: Correlated features double-count evidence
2. **Generative modeling**: Optimizes joint likelihood, not calibration
3. **Strong prior**: MAP with Dirichlet prior biases probabilities

**Detection – Calibration Curve**:
```python
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt

proba = model.predict_proba(X_test)[:, 1]
prob_true, prob_pred = calibration_curve(y_test, proba, n_bins=10)

plt.plot(prob_pred, prob_true, 's-', label='Naive Bayes')
plt.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
plt.xlabel('Mean predicted probability')
plt.ylabel('Fraction of positives')
plt.legend()
plt.show()
# Points below diagonal = overconfident
```

**Comparison**:
| Model | Calibration | Log Loss | When to use |
|-------|-------------|----------|-------------|
| Logistic Regression | Well-calibrated | Low | When probabilities needed |
| Naive Bayes (raw) | Overconfident | Higher | Ranking, text classification |
| Naive Bayes + calibration | Improved | Lower | After Platt/isotonic |

**Fix – Calibrate Probabilities**:
```python
from sklearn.calibration import CalibratedClassifierCV

# Platt scaling (logistic calibration)
calibrated_nb = CalibratedClassifierCV(
    base_estimator=MultinomialNB(alpha=1.0),
    method='sigmoid',  # Platt scaling
    cv=5
)
calibrated_nb.fit(X_train, y_train)

# Isotonic regression (more flexible, needs more data)
calibrated_nb_iso = CalibratedClassifierCV(
    base_estimator=MultinomialNB(alpha=1.0),
    method='isotonic',
    cv=5
)
```

**Caution**: Calibration needs a separate calibration set (not training or test) to avoid optimistic bias.

---

### 4. **High-Dimensional Sparse Data – Text Classification Success**

**Scenario**: Text data with thousands of features (words), most of which are zero (word absent).

**Why NB excels here**:
1. **Sparsity**: Most word pairs never co-occur → independence assumption approximately true
2. **High dimensions**: NB handles high-D well (no iterative optimization)
3. **Small sample**: NB works with small training data (unlike deep learning)

**Example**:
```
Vocabulary size: 10,000 words
Document length: 50 words
Sparsity: 99.5% zeros (only 50 out of 10,000 words present)

Multinomial NB: Works excellently
Logistic Regression: Needs regularization (many features)
SVM with RBF: May overfit
Deep learning: Needs much more data
```

**Metrics to watch**:
- **Sparse data**: Use **PR-AUC** not ROC-AUC (positive class rare)
- **Class imbalance**: Use **F1-score, MCC**
- **Feature hashing**: Can reduce dimensionality, but may hurt interpretability

**Implementation tip**:
```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Use integer counts (not TF-IDF) for Multinomial NB
vectorizer = CountVectorizer(
    max_features=10000,
    binary=False,  # Keep counts for Multinomial
    ngram_range=(1, 2)  # Unigrams + bigrams
)
X_counts = vectorizer.fit_transform(texts)

model = MultinomialNB(alpha=1.0)
model.fit(X_counts, y)
```

---

### 5. **Class Imbalance Handling**

**Scenario**: Binary classification with 98% Class 0, 2% Class 1 (highly imbalanced).

**Problem**: Naive Bayes prior P(y) = 0.02 for minority class → hard to predict minority.

**Detection**:
```python
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))
# Check precision/recall for minority class
```

**Fix – Adjust Prior**:
```python
from sklearn.naive_bayes import MultinomialNB

# Option 1: Adjust class_prior
model = MultinomialNB(class_prior=[0.5, 0.5])  # Equal priors
model.fit(X_train, y_train)

# Option 2: Use fit_prior=False (uniform priors)
model = MultinomialNB(fit_prior=False)  # P(y) = 1/K (uniform)
model.fit(X_train, y_train)

# Option 3: Adjust decision threshold
proba = model.predict_proba(X_test)[:, 1]
y_pred_low_threshold = (proba >= 0.3).astype(int)  # Lower threshold for minority
```

**Effect on metrics**:
| Approach | Precision | Recall | F1 | Use case |
|----------|------------|--------|-----|----------|
| Default prior | High | Low | Medium | Balanced data |
| Equal priors | Medium | High | Medium | Minority class important |
| Lower threshold | Low | High | Medium | FN costly (medical) |
| Higher threshold | High | Low | Medium | FP costly (spam) |

---

### 6. **Continuous vs. Discrete Variants – Wrong Choice Catastrophe**

**Scenario**: Using Gaussian NB on count data (text) or Multinomial NB on continuous features.

**Wrong**: Multinomial NB on continuous features
```python
from sklearn.naive_bayes import MultinomialNB

# WRONG: Multinomial NB expects non-negative integers
X_continuous = np.random.randn(100, 10)  # Can be negative!
model = MultinomialNB()
model.fit(X_continuous, y)  # May fail or give nonsense
```

**Wrong**: Gaussian NB on count data (text)
```python
from sklearn.naive_bayes import GaussianNB

# SUBOPTIMAL: Gaussian NB on text counts (not ideal)
X_counts = vectorizer.fit_transform(texts).toarray()  # Convert to dense
model = GaussianNB()
model.fit(X_counts, y)  # Works but worse than Multinomial NB
```

**Correct variant selection**:
| Data Type | Correct Variant | Reason |
|-----------|-----------------|--------|
| Continuous (real-valued) | Gaussian NB | Models with Normal distribution |
| Count data (integers ≥ 0) | Multinomial NB | Models with Multinomial distribution |
| Binary (0/1) | Bernoulli NB | Models with Bernoulli distribution |
| Text (word counts) | Multinomial NB | Natural fit for word frequencies |
| Text (word presence) | Bernoulli NB | Use if only presence matters |

**Implementation**:
```python
# Continuous features → Gaussian NB
from sklearn.naive_bayes import GaussianNB
gnb = GaussianNB()
gnb.fit(X_continuous, y)

# Count features → Multinomial NB
from sklearn.naive_bayes import MultinomialNB
mnb = MultinomialNB(alpha=1.0)
mnb.fit(X_counts, y)

# Binary features → Bernoulli NB
from sklearn.naive_bayes import BernoulliNB
bnb = BernoulliNB(alpha=1.0)
bnb.fit(X_binary, y)
```

---

### 7. **When NB Fails – Correlated Features Catastrophe**

**Scenario**: Features are highly correlated (e.g., height in cm and height in inches in same feature set).

**Consequence**:
1. **Double-counting**: Both features provide same evidence, but NB counts twice
2. **Overconfidence**: P(y|x) overestimated
3. **Poor calibration**: Probabilities useless for decision-making

**Example**:
```python
# Correlated features: x1 = height_cm, x2 = height_inches (= x1/2.54)
X = np.column_stack([height_cm, height_cm / 2.54])

# NB assumes independent:
# P(x1, x2|y) = P(x1|y) × P(x2|y)  ← WRONG (x2 is deterministic function of x1)
# Result: Severe overconfidence, terrible calibration
```

**Detection**:
```python
# Check for perfect or near-perfect correlation
corr_matrix = np.corrcoef(X_train.T)
np.fill_diagonal(corr_matrix, 0)
if np.any(np.abs(corr_matrix) > 0.95):
    print("Highly correlated features detected!")
    # Remove correlated features or use PCA
```

**Fix**:
1. **Remove redundant features**: Keep only one of correlated pair
2. **Feature engineering**: Create single combined feature
3. **Use different model**: Logistic regression handles correlation better
4. **PCA**: Decorrelate features (but loses interpretability)

---

### 8. **Decision Threshold Adjustment**

**Scenario**: Default threshold 0.5 not optimal for business needs.

**Problem**: NB outputs probabilities, but `predict()` uses 0.5 threshold.

**When to adjust**:
| Business Need | Threshold | Effect |
|---------------|-----------|--------|
| Minimize false negatives (medical) | Lower (0.2-0.3) | ↑ Recall, ↓ Precision |
| Minimize false positives (spam) | Higher (0.7-0.8) | ↓ Recall, ↑ Precision |
| Balance P&R | 0.5 (default) | Balanced |

**Implementation**:
```python
# Get probability predictions
proba = model.predict_proba(X_test)[:, 1]

# Adjust threshold
threshold = 0.3  # More liberal (catch more positives)
y_pred_adjusted = (proba >= threshold).astype(int)

# Find optimal threshold using F1-score
from sklearn.metrics import f1_score
import numpy as np

thresholds = np.arange(0.1, 0.9, 0.05)
f1_scores = [f1_score(y_test, (proba >= t).astype(int)) for t in thresholds]
best_threshold = thresholds[np.argmax(f1_scores)]
print(f"Optimal threshold: {best_threshold:.2f}")

# Cost-based threshold
def expected_cost(threshold, C_FP, C_FN):
    y_pred = (proba >= threshold).astype(int)
    FP = np.sum((y_pred == 1) & (y_test == 0))
    FN = np.sum((y_pred == 0) & (y_test == 1))
    return C_FP * FP + C_FN * FN

# Example: FP costs $10, FN costs $100
costs = [expected_cost(t, C_FP=10, C_FN=100) for t in thresholds]
best_threshold_cost = thresholds[np.argmin(costs)]
```

---

### 9. **Gaussian NB – Non-Gaussian Feature Distributions**

**Scenario**: Features are not normally distributed (skewed, multimodal), but Gaussian NB assumes Gaussian likelihood.

**Problem**:
```
P(x_j|y) = N(x; μ_yj, σ²_yj)  ← Assumes bell curve
Actual distribution: Skewed (e.g., exponential, log-normal)
→ Poor likelihood fit → worse accuracy
```

**Detection**:
```python
import matplotlib.pyplot as plt
import scipy.stats as stats

# Plot feature distributions per class
for cls in np.unique(y_train):
    X_cls = X_train[y_train == cls]
    for j in range(X_cls.shape[1]):
        plt.hist(X_cls[:, j], alpha=0.5, label=f'Class {cls}')
        # Overlay Gaussian fit
        mu, std = np.mean(X_cls[:, j]), np.std(X_cls[:, j])
        x = np.linspace(mu - 3*std, mu + 3*std, 100)
        plt.plot(x, stats.norm.pdf(x, mu, std), 'k--')
    plt.legend()
    plt.show()
    # If histogram doesn't match bell curve → non-Gaussian
```

**Fix**:
1. **Transform features**: Log transform for skewed data
   ```python
   X_log = np.log1p(X)  # log(1+x) handles zeros
   ```
2. **Use different variant**: Try Multinomial/Bernoulli if data is counts/binary
3. **Use discriminative model**: Logistic regression doesn't assume feature distribution

---

### 10. **Small Sample Size – Unstable Estimates**

**Scenario**: Few training samples per class → poor estimates of P(x|y) and P(y).

**Consequences**:
1. **Unstable likelihoods**: Few samples → μ and σ unreliable (Gaussian NB)
2. **Zero counts**: Small data → many words never seen → need more smoothing
3. **Overfitting**: Model memorizes training data

**Detection**:
```python
# Check samples per class
unique, counts = np.unique(y_train, return_counts=True)
for cls, cnt in zip(unique, counts):
    print(f"Class {cls}: {cnt} samples")
    if cnt < 10:
        print("  WARNING: Very few samples!")

# For text: Check vocabulary coverage
feature_counts = model.feature_count_
n_zero = np.sum(feature_counts == 0, axis=1)
print(f"Zero-count features per class: {n_zero}")
```

**Fix**:
1. **Increase smoothing**: Higher α for Laplace smoothing
   ```python
   model = MultinomialNB(alpha=5.0)  # Heavy smoothing for small data
   ```
2. **Get more data**: Best solution
3. **Feature selection**: Reduce dimensionality (fewer features to estimate)
4. **Use prior knowledge**: Strong prior (high α) stabilizes estimates

---

### 11. **Multinomial NB – TF-IDF Trap**

**Scenario**: Using TF-IDF vectors with Multinomial NB.

**Problem**:
```
Multinomial NB assumes: Feature values are integer counts (word frequencies)
TF-IDF: Real-valued, not counts, can be negative (with certain transformers)
→ Violates multinomial assumption → poor performance
```

**Detection**:
```python
from sklearn.feature_extraction.text import TfidfVectorizer

# WRONG for Multinomial NB
tfidf = TfidfVectorizer()
X_tfidf = tfidf.fit_transform(texts)
print(f"TF-IDF min: {X_tfidf.min()}, max: {X_tfidf.max()}")
# If min < 0 or non-integer → bad for Multinomial NB

# CORRECT for Multinomial NB
count_vec = CountVectorizer()
X_counts = count_vec.fit_transform(texts)
print(f"Counts min: {X_counts.min()}, max: {X_counts.max()}")
# Non-negative integers → good for Multinomial NB
```

**Fix**:
```python
# Option 1: Use CountVectorizer (not TF-IDF) with Multinomial NB
from sklearn.feature_extraction.text import CountVectorizer
count_vec = CountVectorizer()
X_counts = count_vec.fit_transform(texts)
mnb = MultinomialNB()
mnb.fit(X_counts, y)

# Option 2: Use TF-IDF with Gaussian NB (or Bernoulli NB with binarization)
from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer()
X_tfidf = tfidf.fit_transform(texts)
gnb = GaussianNB()
gnb.fit(X_tfidf.toarray(), y)  # Convert to dense for Gaussian NB
```

---

### 12. **Bernoulli NB – Document Length Ignored**

**Scenario**: Bernoulli NB only considers word presence/absence, ignoring frequency and document length.

**Problem**:
```
Document 1: "buy" (1 word, "buy" present)
Document 2: "buy buy buy buy buy" (5 words, "buy" present)

Bernoulli NB: Both documents → same feature vector [1]
→ Model treats them identically (ignores frequency)
```

**When this hurts**:
- **Long documents**: Frequency informative (spam often has repeated words)
- **Multiple occurrences**: "buy buy" stronger signal than "buy" once

**When Bernoulli NB is better**:
- **Short texts**: Tweets, SMS (frequency less informative)
- **Presence matters more**: "voted" once vs. multiple times (binary action)

**Comparison**:
```python
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.feature_extraction.text import CountVectorizer

# Multinomial NB: Uses counts
count_vec = CountVectorizer(binary=False)  # Keep counts
X_counts = count_vec.fit_transform(texts)
mnb = MultinomialNB()
mnb.fit(X_counts, y)

# Bernoulli NB: Binary features
count_vec_binary = CountVectorizer(binary=True)  # Convert to 0/1
X_binary = count_vec_binary.fit_transform(texts)
bnb = BernoulliNB()
bnb.fit(X_binary, y)
```

---

## Edge Case Checklist

Before trusting any Naive Bayes model:

- [ ] **Independence checked** – Are features highly correlated? Consider removal or different model.
- [ ] **Smoothing applied** – Using alpha > 0? alpha=0 can cause zero probabilities.
- [ ] **Calibration verified** – Probabilities overconfident? Calibrate if needed.
- [ ] **Correct variant** – Gaussian for continuous, Multinomial for counts, Bernoulli for binary.
- [ ] **No TF-IDF with Multinomial** – Use CountVectorizer for Multinomial NB.
- [ ] **Prior adjusted** – Imbalanced data? Consider equal priors or threshold adjustment.
- [ ] **Gaussian assumption** – Features normally distributed? Transform if skewed.
- [ ] **Small sample warning** – Enough data per class? Increase smoothing.
- [ ] **Threshold chosen** – Is 0.5 optimal? Adjust based on business needs.
- [ ] **Text preprocessing** – Appropriate for variant (counts vs. binary).

---

## Real-World Case Studies

### Case 1: Spam Filter (Multinomial NB)
- **Data**: Email text (word counts)
- **Class imbalance**: 70% ham, 30% spam
- **Challenge**: Correlation between "buy" and "now" (overconfidence)
- **Solution**: Laplace smoothing (α=1), threshold=0.5 (default)
- **Metrics**: Precision > 95% (don't misclassify ham), Recall ~ 90%

### Case 2: Medical Diagnosis (Gaussian NB)
- **Data**: Continuous biomarkers (blood pressure, cholesterol, etc.)
- **Class imbalance**: 95% healthy, 5% disease
- **Challenge**: Small positive class sample (only 50 cases)
- **Solution**: Increase smoothing, lower threshold (recall prioritized), calibrate probabilities
- **Metrics**: Recall > 99% (catch all disease), Precision ~ 30% (acceptable false alarms)

### Case 3: Sentiment Analysis (Bernoulli NB)
- **Data**: Movie reviews (word presence only)
- **Challenge**: Short reviews (tweets), frequency less informative
- **Solution**: Bernoulli NB with binary features, Unigrams + Bigrams
- **Metrics**: F1-score ~ 0.82, PR-AUC ~ 0.85

---

## Final Pitfall: **Single Metric Obsession**

**Never** optimize a single metric in isolation.

**Always ask**:
1. **What's the business objective?** → translate to cost matrix
2. **What's the data type?** → choose correct NB variant (Gaussian/Multinomial/Bernoulli)
3. **Are probabilities used?** → check calibration (NB overconfident)
4. **Is the threshold fixed?** → evaluate at operational point
5. **Are features independent?** → if not, accept or use different model

**Bottom line**: Naive Bayes is fast and works well for text, but understand its assumptions and limitations before deploying.
