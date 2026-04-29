# Naive Bayes – Interview Mastery

Curated interview questions ranging from Junior to Staff Engineer levels. Each includes a concise model answer.

---

## Junior Level (0–2 years experience)

### Q1: What is Naive Bayes and why is it called "naive"?

**Answer**:
Naive Bayes is a **generative classifier** based on Bayes' theorem with a "naive" assumption:
```
P(y|x) = P(x|y) × P(y) / P(x)
```
The "naive" part: Assumes **features are conditionally independent given the class**:
```
P(x₁, x₂, ..., xₙ | y) = Π P(xⱼ | y)
```
This simplifies computation but is often violated in practice (features can be correlated).

**Why use it?**: Fast training, works well with small data and high-dimensional sparse data (text classification).

---

### Q2: Explain Bayes' theorem and derive the Naive Bayes formula.

**Answer**:
**Bayes' theorem**:
```
P(y|x) = P(x|y) × P(y) / P(x)
```
Where:
- `P(y|x)` = Posterior (probability of class given features)
- `P(x|y)` = Likelihood (probability of features given class)
- `P(y)` = Prior (probability of class)
- `P(x)` = Evidence (normalization constant)

**Naive Bayes derivation**:
```
P(y|x₁, x₂, ..., xₙ) = P(x₁, x₂, ..., xₙ | y) × P(y) / P(x₁, x₂, ..., xₙ)
```
Apply naive assumption (conditional independence):
```
= [Π P(xⱼ | y)] × P(y) / P(x)
```
Since `P(x)` is constant for all `y`, we use:
```
P(y|x) ∝ P(y) × Π P(xⱼ | y)
```
Prediction: `ŷ = argmax_y P(y) × Π P(xⱼ | y)`

---

### Q3: What are the three main variants of Naive Bayes? When do you use each?

**Answer**:

| Variant | Data Type | Distribution | Use Case |
|---------|-----------|--------------|----------|
| **Gaussian NB** | Continuous (real-valued) | Normal (Gaussian) | Continuous features (height, weight, pixel intensity) |
| **Multinomial NB** | Count data (integers ≥ 0) | Multinomial | Text classification (word counts), discrete counts |
| **Bernoulli NB** | Binary (0/1) | Bernoulli | Binary features (word presence/absence), short texts |

**Key difference**:
- **Multinomial**: Uses **counts** (frequency matters)
- **Bernoulli**: Uses **presence/absence** only (ignores frequency)

---

### Q4: What is Laplace smoothing and why do we need it?

**Answer**:
**Problem**: If a feature value never appears with a class in training:
```
P(word|spam) = count(word, spam) / count(total words, spam) = 0/N = 0
```
Then: `P(spam|"bitcoin deal") ∝ 0 × ... = 0` → entire probability becomes zero!

**Laplace smoothing (Add-α smoothing)**:
```
P_smoothed(word|c) = (count(word, c) + α) / (count(total words, c) + α × V)
```
Where:
- `α` = smoothing parameter (typically 1 for Laplace)
- `V` = vocabulary size (number of unique features)

**Effect**: No probability is exactly zero; adds α to each count.

**Example**:
```
Without smoothing: P("bitcoin"|spam) = 0/500 = 0
With Laplace (α=1): P("bitcoin"|spam) = (0+1)/(500+1×1000) = 1/1500 ≈ 0.00067
```

---

### Q5: Why do we use log probabilities in Naive Bayes?

**Answer**:
**Problem**: Multiplying many small probabilities causes **underflow**:
```
P(y|x) = P(y) × P(x₁|y) × P(x₂|y) × ... × P(x₁₀₀|y)
        ≈ 0.5 × (0.1)^100 = 0.5 × 10^(-100) → UNDERFLOW (too small)
```

**Solution**: Use log probabilities (addition instead of multiplication):
```
log P(y|x) = log P(y) + Σ log P(xⱼ | y) - log P(x)
```

**Benefits**:
1. **Numerical stability**: No underflow (log of small number is manageable negative)
2. **Monotonic**: `argmax P(y|x) = argmax log P(y|x)`
3. **Faster**: Addition is cheaper than multiplication

**Implementation**:
```python
log_prior = np.log(model.class_prior_)
log_likelihood = np.log(model.feature_log_prob_)
log_posterior = log_prior + X @ log_likelihood.T
prediction = np.argmax(log_posterior, axis=1)
```

---

### Q6: What is the difference between MAP estimation and MLE in Naive Bayes?

**Answer**:

**Maximum Likelihood Estimation (MLE)**:
```
θ_MLE = argmax P(D|θ) = argmax Π P(x_i, y_i | θ)
```
- Finds parameters maximizing likelihood of observed data
- **Zero probability problem**: If count = 0 → P = 0

**Maximum A Posteriori (MAP) Estimation**:
```
θ_MAP = argmax P(θ|D) = argmax P(D|θ) × P(θ)
```
- Incorporates **prior** P(θ) on parameters
- **Laplace smoothing is MAP with Dirichlet prior**

**Connection**:
- MLE → No smoothing (α = 0) → can have zero probabilities
- MAP with Dirichlet(α) prior → Laplace smoothing with parameter α
- α = 1: Laplace smoothing (add 1)
- α → 0: Approaches MLE
- α → ∞: Uniform distribution (all features equal)

---

### Q7: Define accuracy, precision, and recall in your own words.

**Answer**:

**Accuracy**: Fraction of total predictions that are correct.
```
Acc = (TP + TN) / (TP + TN + FP + FN)
```
*"Out of all predictions, how many were right?"*

**Precision**: Of all predicted positives, how many are actually positive?
```
Prec = TP / (TP + FP)
```
*"When we say positive, are we correct?"*

**Recall**: Of all actual positives, how many did we catch?
```
Rec = TP / (TP + FN)
```
*"Did we find all the positives?"*

---

### Q8: When would you use precision over recall, or vice versa?

**Answer**:

**Precision-focused** (minimize false positives):
- Spam detection (don't want good email marked spam)
- Medical test for rare disease (don't alarm healthy people)
- Fraud alert (don't flag legitimate transactions)

**Recall-focused** (minimize false negatives):
- Cancer screening (don't miss any cases)
- Fraud detection (don't let fraud slip through)
- Fire alarm (don't miss any fires)

**Balanced**: F1-score when both matter equally.

---

### Q9: What is the difference between Gaussian, Multinomial, and Bernoulli Naive Bayes in terms of the likelihood function?

**Answer**:

**Gaussian NB**:
```
P(xⱼ | y) = N(xⱼ; μ_{y,j}, σ²_{y,j}) = (1/√(2πσ²)) exp(-(x-μ)²/(2σ²))
```
Models features as **normal distribution** per class.

**Multinomial NB**:
```
P(x | y) = Multinomial(x; n, p_y) = (n! / Π xⱼ!) × Π p_{y,j}^{xⱼ}
```
Models features as **multinomial distribution** (counts sum to n).

**Bernoulli NB**:
```
P(xⱼ | y) = Bernoulli(xⱼ; p_{y,j}) = p_{y,j}^{xⱼ} × (1-p_{y,j})^{(1-xⱼ)}
```
Models features as **Bernoulli trials** (binary 0/1).

---

### Q10: Why is Naive Bayes considered a "generative" model?

**Answer**:
Naive Bayes is **generative** because it models the **joint distribution** P(x, y):
```
P(x, y) = P(x|y) × P(y)
```
It learns:
1. **Prior** P(y) – class distribution
2. **Likelihood** P(x|y) – feature distribution per class

**Generative vs. Discriminative**:
| Type | Models | Examples |
|------|--------|----------|
| **Generative** | P(x, y) or P(x\|y) and P(y) | Naive Bayes, HMM, GMM |
| **Discriminative** | P(y\|x) directly | Logistic Regression, SVM, Neural Nets |

**Why "generative"?**: Can **generate** synthetic data by sampling y from P(y), then x from P(x|y).

---

## Mid Level (2–5 years experience)

### Q11: Derive the decision boundary for Gaussian Naive Bayes. Why is it quadratic?

**Answer**:

**Gaussian NB**:
```
P(y|x) ∝ P(y) × Π (1/σ_{y,j}) exp(-(xⱼ - μ_{y,j})² / (2σ²_{y,j}))
```

Take log (monotonic):
```
log P(y|x) = log P(y) - Σ [log(σ_{y,j}) + (xⱼ - μ_{y,j})² / (2σ²_{y,j})]
```

**Decision boundary** (between classes 0 and 1): Set log P(y=0|x) = log P(y=1|x):
```
log P(y=0) - Σ [(xⱼ - μ₀ⱼ)² / (2σ²₀ⱼ)] = log P(y=1) - Σ [(xⱼ - μ₁ⱼ)² / (2σ²₁ⱼ)]
```

The `(xⱼ - μ)²` terms are **quadratic** → decision boundary is **quadratic curve** (not linear like Logistic Regression).

**Special case**: If `σ₀ⱼ = σ₁ⱼ = σⱼ` (equal variances), the quadratic terms cancel → **linear boundary**.

---

### Q12: How does the independence assumption affect Naive Bayes performance?

**Answer**:

**Assumption**: Features are conditionally independent given class:
```
P(x₁, x₂, ..., xₙ | y) = Π P(xⱼ | y)
```

**When violated** (features correlated):
1. **Probability estimates distorted**: Evidence "double-counted" → overconfident predictions
2. **Rankings often preserved**: AUC may still be good (decision boundary reasonable)
3. **Calibration worsened**: Probabilities further from true frequencies

**Empirical finding**:
- **Text classification**: Works well despite violation (most word pairs never co-occur in short docs)
- **High-dimensional sparse data**: Independence approx. true (few feature pairs co-occur)
- **Dense data with correlation**: Worse calibration, but ranking (AUC) often still good

**Example**:
```
Spam: "buy" and "now" correlated
NB: P(spam|"buy now") = P(buy|spam) × P(now|spam)  ← Treats as independent
True: P(buy, now|spam) > P(buy|spam) × P(now|spam)  (positive correlation)
Result: NB overconfident (double-counts evidence)
```

---

### Q13: Compare Naive Bayes to Logistic Regression. When would you choose each?

**Answer**:

| Aspect | Naive Bayes | Logistic Regression |
|--------|-------------|-------------------|
| **Type** | Generative (models P(x\|y)) | Discriminative (models P(y\|x)) |
| **Assumptions** | Feature independence given class | Linearity of log-odds |
| **Training speed** | Very fast (count/fit distributions) | Slower (iterative optimization) |
| **Data needs** | Works with small data | Needs more data |
| **Probability calibration** | Often overconfident | Well-calibrated |
| **High-dim sparse data** | Excellent (text) | Needs regularization |
| **Correlated features** | Hurt (violates assumption) | Handles well |
| **Decision boundary** | Quadratic (Gaussian NB) | Linear |
| **Online learning** | Easy (update counts) | SGD variant available |

**Choose Naive Bayes when**:
- Text classification (natural fit for Multinomial NB)
- Small training data
- Need fast training/inference
- High-dimensional sparse features

**Choose Logistic Regression when**:
- Well-calibrated probabilities needed
- Features correlated
- Enough data available
- Interpretability of coefficients matters

---

### Q14: How do you handle the zero probability problem in Naive Bayes?

**Answer**:

**Problem**: Unseen feature values in training cause zero probabilities:
```
P(word|class) = 0 / N = 0 → P(class|x) = 0 regardless of other evidence
```

**Solution 1: Laplace Smoothing (Add-α)**:
```python
from sklearn.naive_bayes import MultinomialNB
model = MultinomialNB(alpha=1.0)  # Add 1 to all counts (Laplace)
```
```
P_smoothed(word|c) = (count(word, c) + α) / (count(total, c) + α × V)
```

**Solution 2: Choose appropriate α**:
- `α = 1.0`: Laplace smoothing (default)
- `α = 0.5`: Jeffreys smoothing (better for small data)
- `α < 1.0`: Less smoothing
- `α > 1.0`: More smoothing (more uniform)

**Solution 3: Ensure coverage**:
- Use large enough training set
- For text: Include diverse documents

**Verification**:
```python
# Check for zero probabilities
proba = model.predict_proba(X_test)
if np.any(proba == 0):
    print("Zero probability detected – increase smoothing (alpha)")
```

---

### Q15: What is the time complexity of training and predicting with Naive Bayes?

**Answer**:

**Training**:
- **Gaussian NB**: O(n × d) – compute mean and variance per feature per class
- **Multinomial NB**: O(n × d) – count feature occurrences per class
- **Bernoulli NB**: O(n × d) – count binary feature occurrences per class

Where `n` = number of samples, `d` = number of features.

**Prediction**:
- Compute `P(y) × Π P(xⱼ|y)` for each class
- Time: O(d × k) per sample, where `k` = number of classes
- With log probabilities: Just matrix multiplication

**Comparison**:
| Model | Training | Prediction |
|-------|----------|------------|
| Naive Bayes | O(n×d) | O(d×k) |
| Logistic Regression | O(n×d×iterations) | O(d) |
| SVM | O(n²×d) or O(n×d²) | O(d×support_vectors) |

**Why NB is fast**: No iterative optimization; just counting/statistics.

---

### Q16: How does Naive Bayes handle text classification? What preprocessing is needed?

**Answer**:

**Multinomial NB for text**:
1. **Convert text to counts**: Bag-of-words representation
   ```python
   from sklearn.feature_extraction.text import CountVectorizer
   vectorizer = CountVectorizer()
   X_counts = vectorizer.fit_transform(texts)
   ```
2. **Fit Multinomial NB**: Learns P(word|class) for each class
3. **Predict**: P(class|document) ∝ P(class) × Π P(word|class)^count(word)

**Preprocessing steps**:
1. **Tokenization**: Split text into words
2. **Lowercasing**: "Buy" and "buy" → same word
3. **Stop word removal** (optional): Remove common words ("the", "and")
4. **Stemming/Lemmatization** (optional): "running" → "run"
5. **N-grams** (optional): Include bigrams ("not good" vs. "good")

**Important**:
- Use **CountVectorizer** (not TF-IDF) for Multinomial NB
- **Laplace smoothing** (alpha=1) prevents zero probabilities for unseen words
- **Binary features?** Use Bernoulli NB instead

---

### Q17: Explain how the prior probability affects Naive Bayes predictions.

**Answer**:
```
P(y|x) ∝ P(y) × Π P(xⱼ | y)
```
Prior `P(y)` acts as a **weight** on the likelihood.

**Effect of prior**:
- **Strong prior** (e.g., P(spam) = 0.9): Model biased toward spam class
- **Weak prior** (e.g., P(spam) = 0.5): Likelihoods dominate

**Example** (rare disease, prior = 0.01):
```
P(disease|symptoms) ∝ 0.01 × P(symptoms|disease)
P(healthy|symptoms) ∝ 0.99 × P(symptoms|healthy)

Even if P(symptoms|disease) > P(symptoms|healthy),
the prior can dominate if symptoms are not strong enough evidence.
```

**Adjusting prior**:
```python
# Equal priors (ignore class imbalance)
model = MultinomialNB(class_prior=[0.5, 0.5])

# Uniform priors (fit_prior=False)
model = MultinomialNB(fit_prior=False)  # P(y) = 1/K
```

**When to adjust**: Imbalanced data where minority class is important (medical diagnosis, fraud detection).

---

### Q18: What is the difference between Multinomial and Bernoulli Naive Bayes for text?

**Answer**:

| Aspect | Multinomial NB | Bernoulli NB |
|--------|----------------|--------------|
| **Features** | Word counts (integers) | Word presence (0/1) |
| **Frequency** | Uses frequency information | Ignores frequency (only presence) |
| **Document length** | Accounts for length (more words = more evidence) | Ignores length (long doc = short doc if same words present) |
| **Sparse data** | Handles well | Handles well |
| **Short texts** | Less optimal (little frequency info) | Better (presence matters more) |

**Example**:
```
Document: "buy buy now"

Multinomial NB:
  Vector: [2, 1]  ("buy"=2, "now"=1)
  Uses frequency: "buy" appears twice → more evidence

Bernoulli NB:
  Vector: [1, 1]  ("buy"=1, "now"=1)
  Ignores frequency: "buy" twice = "buy" once
```

**When to use Bernoulli**:
- Short texts (tweets, SMS)
- When word frequency doesn't matter (binary action: voted vs. not)
- Binary bag-of-words representation

---

### Q19: How do you evaluate Naive Bayes when probabilities are poorly calibrated?

**Answer**:

**Problem**: NB probabilities are often **overconfident** (poor calibration).

**Don't use** (misleading):
- **Log Loss**: Penalizes poor calibration heavily
- **Brier Score**: Measures calibration error

**Use instead** (ranking-based, less sensitive to calibration):
1. **ROC-AUC**: Measures ranking quality (often still good despite poor calibration)
2. **PR-AUC**: For imbalanced data
3. **Accuracy, Precision, Recall, F1**: Threshold-dependent, less sensitive to calibration

**If probabilities needed**:
1. **Calibrate** NB probabilities:
   ```python
   from sklearn.calibration import CalibratedClassifierCV
   calibrated_nb = CalibratedClassifierCV(
       base_estimator=MultinomialNB(),
       method='sigmoid',  # Platt scaling
       cv=5
   )
   calibrated_nb.fit(X_train, y_train)
   ```
2. **Use Logistic Regression** instead (better calibrated)

**Diagnostic**:
```python
from sklearn.calibration import calibration_curve
proba = model.predict_proba(X_test)[:, 1]
prob_true, prob_pred = calibration_curve(y_test, proba, n_bins=10)
# Plot prob_true vs. prob_pred; NB points below diagonal (overconfident)
```

---

### Q20: Why is Naive Bayes particularly successful for text classification?

**Answer**:

**Reasons**:

1. **High-dimensional sparse data**: Text has thousands of features (words), most of which are zero (absent). NB handles high-D well.

2. **Independence assumption approximately true**: In short documents, most word pairs never co-occur → effectively independent.

3. **Small training data**: NB works well with little data (unlike deep learning).

4. **Fast training/inference**: O(n×d) training, critical for large text corpora.

5. **Natural fit for counts**: Multinomial NB models word counts naturally.

6. **Robust to irrelevant features**: Adding irrelevant words doesn't hurt much (NB ignores them via low P(word|class)).

**Empirical evidence**: NB often performs as well as complex models (SVM, neural nets) for text classification, especially with small training sets.

**Example** (spam detection):
- Features: 10,000 unique words
- Document: 50 words (99.5% sparse)
- NB: Excellent performance, fast training
- Deep learning: Needs 100,000+ documents for comparable performance

---

## Senior Level (5+ years experience)

### Q21: Prove that the MAP estimate for multinomial parameters with a Dirichlet prior is equivalent to Laplace smoothing.

**Answer**:

**Multinomial likelihood** (for class c):
```
L(p_c) = Π (p_{c,j})^{x_j}
```
Where `x_j` = count of word j, `Σ x_j = n`, `Σ p_{c,j} = 1`.

**Dirichlet prior** on `p_c`:
```
P(p_c) ∝ Π (p_{c,j})^{α-1}
```
Where `α` = concentration parameter (α=1 for Laplace).

**Posterior** (MAP = argmax posterior):
```
P(p_c | data) ∝ L(p_c) × P(p_c)
              ∝ Π (p_{c,j})^{x_j} × Π (p_{c,j})^{α-1}
              = Π (p_{c,j})^{x_j + α - 1}
```

To find MAP, maximize log-posterior with constraint `Σ p_{c,j} = 1` (use Lagrange multiplier):
```
ℓ(p_c) = Σ (x_j + α - 1) log(p_{c,j}) + λ(1 - Σ p_{c,j})
```

Derivative w.r.t. `p_{c,j}`:
```
∂ℓ/∂p_{c,j} = (x_j + α - 1) / p_{c,j} - λ = 0
→ p_{c,j} = (x_j + α - 1) / λ
```

Apply constraint `Σ p_{c,j} = 1`:
```
Σ (x_j + α - 1) / λ = 1
→ λ = Σ (x_j + α - 1) = n + V(α - 1)
```

Final MAP estimate:
```
p_{c,j}^{MAP} = (x_j + α - 1) / (n + V(α - 1))
```
For `α = 1` (Laplace): `p_{c,j} = (x_j + 1) / (n + V)` → **Laplace smoothing**!

---

### Q22: Derive the log-likelihood for Gaussian Naive Bayes and show how to compute the MLE parameters.

**Answer**:

**Gaussian NB likelihood**:
```
P(x|y=c) = Π (1/√(2πσ²_{c,j})) exp(-(x_j - μ_{c,j})² / (2σ²_{c,j}))
```

**Log-likelihood** for one sample:
```
log P(x|y=c) = Σ [log(1/√(2πσ²_{c,j})) - (x_j - μ_{c,j})² / (2σ²_{c,j})]
             = -d/2 log(2π) - Σ [log(σ_{c,j}) + (x_j - μ_{c,j})² / (2σ²_{c,j})]
```

**MLE for μ_{c,j}**:
Maximize log-likelihood w.r.t. `μ_{c,j}`:
```
∂/∂μ_{c,j} = Σ (x_j - μ_{c,j}) / σ²_{c,j} = 0
→ μ_{c,j}^{MLE} = (1/n_c) Σ_{i:y_i=c} x_{i,j}
```
(Sample mean of feature j for class c).

**MLE for σ²_{c,j}**:
Maximize log-likelihood w.r.t. `σ²_{c,j}`:
```
∂/∂σ²_{c,j} = -1/(2σ²_{c,j}) + (x_j - μ_{c,j})² / (2σ²_{c,j}²) = 0
→ σ²_{c,j}^{MLE} = (1/n_c) Σ_{i:y_i=c} (x_{i,j} - μ_{c,j})²
```
(Sample variance of feature j for class c).

---

### Q23: Explain how Naive Bayes can be used for online learning (streaming data).

**Answer**:

**Online learning**: Update model incrementally as new data arrives.

**Naive Bayes is naturally online**:

**Multinomial NB**:
- Maintain counts: `feature_count_[c, j]` and `class_count_[c]`
- New sample `(x, y=c)`:
  ```
  feature_count_[c, j] += x_j  (add counts)
  class_count_[c] += 1
  ```
- Update likelihood: `P(word|class) = feature_count_[c, j] / class_count_[c]`

**Implementation**:
```python
from sklearn.naive_bayes import MultinomialNB
import numpy as np

model = MultinomialNB()
# Initial partial fit (need to specify all classes)
model.partial_fit(X_init, y_init, classes=[0, 1])

# Streaming updates
for X_batch, y_batch in data_stream:
    model.partial_fit(X_batch, y_batch)  # No classes argument (already set)
```

**Gaussian NB**:
- Maintain sufficient statistics: `mean`, `var`, `n_samples` per class
- New sample `(x, y=c)`:
  ```
  n_c += 1
  mean_c = mean_c + (x - mean_c) / n_c  (online mean update)
  # Similarly update variance with Welford's algorithm
  ```

**Advantages**:
- Extremely fast updates (just counting)
- Low memory (store only sufficient statistics)
- Works for massive streaming data

---

### Q24: Compare the bias-variance trade-off of Naive Bayes vs. Logistic Regression.

**Answer**:

| Aspect | Naive Bayes | Logistic Regression |
|--------|-------------|-------------------|
| **Bias** | High (independence assumption often wrong) | Low (no independence assumption) |
| **Variance** | Low (simple model, few parameters) | Higher (more parameters, sensitive to data) |
| **Small n** | Better (low variance dominates) | Worse (high variance, overfits) |
| **Large n** | Worse (high bias can't reduce) | Better (low bias, variance reduces with n) |

**Why NB has high bias, low variance**:
- **High bias**: Independence assumption is wrong → can't fit true distribution no matter how much data
- **Low variance**: Few parameters (just P(xⱼ\|y) and P(y)) → stable across training sets

**Why LR has low bias, higher variance**:
- **Low bias**: Models true P(y\|x) without independence assumption
- **Higher variance**: More parameters (weights for each feature) → sensitive to training data

**Empirical**:
- **Small data** (< 1000 samples): NB often outperforms LR
- **Large data** (> 10,000 samples): LR often outperforms NB (bias dominates for NB)

---

### Q25: How would you handle correlated features in Naive Bayes?

**Answer**:

**Problem**: Correlated features violate independence assumption → overconfident predictions.

**Solutions**:

1. **Feature selection**: Remove highly correlated features
   ```python
   from sklearn.feature_selection import VarianceThreshold
   # Remove features with low variance (often correlated)
   selector = VarianceThreshold(threshold=0.1)
   X_selected = selector.fit_transform(X)
   ```

2. **Feature transformation**: Decorrelate with PCA
   ```python
   from sklearn.decomposition import PCA
   pca = PCA(n_components=0.95)  # Keep 95% variance
   X_pca = pca.fit_transform(X)
   # NB on PCA features (now independent by construction)
   ```
   **Caveat**: Loses interpretability (features are linear combinations).

3. **Use discriminative model**: Logistic Regression handles correlation naturally.

4. **Average correlated features**: If "height_cm" and "height_inches" correlated → keep one or average.

5. **Accept it**: For text classification, NB often works well despite correlation (most pairs never co-occur).

**Detection**:
```python
import numpy as np
corr_matrix = np.corrcoef(X.T)
np.fill_diagonal(corr_matrix, 0)
if np.any(np.abs(corr_matrix) > 0.7):
    print("Highly correlated features detected!")
```

---

### Q26: Explain the evidence term P(x) in Bayes' theorem. Why do we often ignore it?

**Answer**:

**Bayes' theorem**:
```
P(y|x) = P(x|y) × P(y) / P(x)
```
Where `P(x) = Σ_y P(x|y) × P(y)` is the **evidence** (normalization constant).

**Why ignore it?**:
For classification, we only care about **which class has highest posterior**:
```
ŷ = argmax_y P(y|x)
   = argmax_y P(x|y) × P(y) / P(x)
   = argmax_y P(x|y) × P(y)  (since P(x) is constant for all y)
```

**P(x) doesn't affect the argmax** because it's the same for all classes.

**When you need P(x)**:
- **Probability calibration**: If you need actual P(y\|x) values (not just rankings)
- **Anomaly detection**: P(x) small → sample is anomalous
- **Model comparison**: Compute marginal likelihood P(D) = Π P(x_i) for model selection

**Computing P(x)**:
```python
# For Multinomial NB
prior = model.class_prior_
likelihood = model.feature_log_prob_
log_evidence = np.logaddexp.reduce(prior[:, np.newaxis] + X @ likelihood.T, axis=1)
# P(x) = exp(log_evidence)
```

---

### Q27: How does the number of features affect Naive Bayes performance?

**Answer**:

**High-dimensional benefits**:
1. **Sparsity**: Most features are zero → independence approx. true
2. **Few parameters**: O(d × k) parameters (d = features, k = classes) → doesn't overfit
3. **Irrelevant features**: NB robust (low P(xⱼ\|y) → little impact)

**Curse of dimensionality**:
1. **Data sparsity**: Need exponentially more samples to fill feature space
2. **Zero counts**: More features → more zeros → need more smoothing
3. **Computation**: Prediction O(d × k) grows with d

**Optimal number of features**:
- **Small d** (< 100): NB works, but LR may be better (low bias of LR matters)
- **Medium d** (100–10,000): NB excels (text classification sweet spot)
- **Huge d** (> 100,000): Consider feature selection or dimensionality reduction

**Feature selection for NB**:
```python
from sklearn.feature_selection import SelectKBest, chi2
# Chi-square test for feature selection (good for NB)
selector = SelectKBest(chi2, k=10000)
X_selected = selector.fit_transform(X, y)
```

---

### Q28: Implement Naive Bayes from scratch (Multinomial variant).

**Answer**:

```python
import numpy as np

class MultinomialNBScratch:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes_ = None
        self.class_prior_ = None
        self.feature_log_prob_ = None
        self.class_count_ = None
        self.feature_count_ = None
        
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]
        
        self.class_count_ = np.zeros(n_classes)
        self.feature_count_ = np.zeros((n_classes, n_features))
        
        # Count features per class
        for idx, c in enumerate(self.classes_):
            X_c = X[y == c]
            self.class_count_[idx] = X_c.shape[0]
            self.feature_count_[idx] = X_c.sum(axis=0)
        
        # Compute priors
        self.class_prior_ = self.class_count_ / np.sum(self.class_count_)
        
        # Compute smoothed log probabilities
        # P(word|c) = (count + alpha) / (total_words + alpha * V)
        smoothed_counts = self.feature_count_ + self.alpha
        total_words = self.feature_count_.sum(axis=1)[:, np.newaxis] + self.alpha * n_features
        self.feature_log_prob_ = np.log(smoothed_counts) - np.log(total_words)
        
    def predict_log_proba(self, X):
        # log P(y|x) = log P(y) + Σ log P(x_j|y)
        log_prior = np.log(self.class_prior_)
        log_likelihood = X @ self.feature_log_prob_.T
        return log_prior + log_likelihood
    
    def predict_proba(self, X):
        log_proba = self.predict_log_proba(X)
        # Normalize to get probabilities (softmax)
        log_proba_max = np.max(log_proba, axis=1, keepdims=True)
        exp_log_proba = np.exp(log_proba - log_proba_max)
        return exp_log_proba / np.sum(exp_log_proba, axis=1, keepdims=True)
    
    def predict(self, X):
        log_proba = self.predict_log_proba(X)
        return self.classes_[np.argmax(log_proba, axis=1)]

# Usage
model = MultinomialNBScratch(alpha=1.0)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```

---

### Q29: When would you NOT use Naive Bayes?

**Answer**:

**Don't use NB when**:

1. **Probabilities needed and calibration critical**: NB is overconfident → use Logistic Regression.

2. **Features highly correlated**: Violates independence assumption → use Logistic Regression, SVM, or tree-based models.

3. **True decision boundary is linear and data dense**: Logistic Regression will be more accurate (lower bias).

4. **Continuous features with non-Gaussian distributions**: Gaussian NB assumes normality → use Logistic Regression or transform features.

5. **Feature interactions matter**: NB can't model interactions → use tree-based models or neural nets.

6. **Sequential data (time series, text with order)**: NB ignores order → use HMM, LSTM, or Transformer.

7. **Imbalanced data with minority class critical**: Prior may dominate → use cost-sensitive learning or different model.

**Better alternatives**:
| Scenario | Better Model |
|----------|---------------|
| Need calibrated probabilities | Logistic Regression |
| Correlated features | Logistic Regression, SVM |
| Complex interactions | Random Forest, XGBoost |
| Sequential data | RNN, LSTM, Transformer |
| Non-linear boundaries | Kernel SVM, Neural Nets |

---

### Q30: How would you monitor Naive Bayes model performance in production for text classification?

**Answer**:

**Monitoring layers**:

1. **Data drift** (vocabulary shift):
   - New words not in training vocabulary
   - Track: % of OOV (out-of-vocabulary) words
   - Alert if OOV > 5% → retrain with updated vocabulary

2. **Concept drift** (topic change):
   - P(word\|class) changes over time
   - Track: Distribution of predicted classes (should be stable)
   - Alert if class distribution shifts significantly

3. **Performance metrics** (with delayed labels):
   - Track precision, recall, F1 on validated samples
   - Use windowed metrics (last 7 days vs. baseline)

4. **Prediction confidence**:
   - Track distribution of predicted probabilities
   - Shift toward 0.5 → model uncertain → feature drift
   - Alert if mean confidence drops > 10%

5. **System health**:
   - Inference latency (NB should be < 1ms per doc)
   - Error rate (exceptions during prediction)
   - Throughput (docs/sec)

**Implementation**:
```python
import numpy as np
from collections import Counter

class NBBonitor:
    def __init__(self, model, vectorizer, window_size=1000):
        self.model = model
        self.vectorizer = vectorizer
        self.window_size = window_size
        self.predictions = []
        self.confidences = []
        
    def predict_with_monitoring(self, texts):
        X = self.vectorizer.transform(texts)
        
        # OOV monitoring
        feature_names = set(self.vectorizer.get_feature_names_out())
        for text in texts:
            words = text.split()
            oov = sum(1 for w in words if w not in feature_names) / len(words)
            if oov > 0.05:
                print(f"High OOV: {oov:.2%}")
        
        # Predict
        proba = self.model.predict_proba(X)
        conf = np.max(proba, axis=1)
        pred = np.argmax(proba, axis=1)
        
        # Update window
        self.predictions.extend(pred)
        self.confidences.extend(conf)
        if len(self.predictions) > self.window_size:
            self.predictions = self.predictions[-self.window_size:]
            self.confidences = self.confidences[-self.window_size:]
        
        # Check confidence drift
        mean_conf = np.mean(self.confidences)
        if mean_conf < 0.7:
            print(f"Low confidence alert: {mean_conf:.2f}")
        
        return pred
```

---

## Staff Engineer Level (Architectural & Strategic)

### Q31: Design a large-scale text classification system using Naive Bayes. Consider scalability, latency, and maintenance.

**Answer**:

**Architecture**:

```
┌─────────────┐
│  Document   │
│  Ingestion  │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Preprocessing│  (tokenize, lowercase, stopword removal)
│  Pipeline    │
└──────┬──────┘
       │
       ▼
┌─────────────┐     ┌──────────────┐
│Feature Extract│───▶│  Model       │
│ (CountVec)   │    │  (Multinomial)│
└─────────────┘     └──────┬───────┘
                           │
                           ▼
                    ┌──────────────┐
                    │Predictions   │
                    │+ Confidence  │
                    └──────────────┘
```

**Scalability considerations**:

1. **Training**:
   - **Distributed counting**: Use Spark to count word frequencies across massive corpus
   - **Incremental training**: `partial_fit()` for streaming data
   - **Feature hashing**: Reduce memory (hash words to fixed dimension)
     ```python
     from sklearn.feature_extraction.text import HashingVectorizer
     vectorizer = HashingVectorizer(n_features=2**18)  # 262K buckets
     ```

2. **Inference latency**:
   - NB prediction: O(d × k) → < 1ms per document
   - **Optimization**: Precompute log probabilities, use sparse matrix operations
   - **Batching**: Predict in batches of 1000+ for throughput

3. **Memory**:
   - Store only `class_prior_` (k,) and `feature_log_prob_` (k × d)
   - For d=100K, k=10: ~800KB (fits in RAM easily)

4. **Maintenance**:
   - **Retraining**: Periodically (monthly) or on drift detection
   - **A/B testing**: Compare new model vs. old on 5% traffic
   - **Monitoring**: Track OOV rate, prediction confidence, class distribution

**Implementation snippet**:
```python
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import HashingVectorizer
import joblib

# Train (can be done offline)
vectorizer = HashingVectorizer(n_features=2**18, alternate_sign=False)
# In practice, use distributed counting (Spark) for massive data
# Then fit NB on aggregated counts

# Save model
joblib.dump({'vectorizer': vectorizer, 'model': model}, 'nb_pipeline.pkl')

# Load for inference (fast)
pipeline = joblib.load('nb_pipeline.pkl')
def predict(texts):
    X = pipeline['vectorizer'].transform(texts)
    return pipeline['model'].predict(X)
```

---

### Q32: Compare Naive Bayes, Logistic Regression, and SVM for text classification. Include trade-offs.

**Answer**:

| Aspect | Naive Bayes | Logistic Regression | SVM (Linear) |
|--------|-------------|-------------------|---------------|
| **Training speed** | Very fast (O(n×d)) | Medium (iterative) | Slow (O(n²×d) or more) |
| **Prediction speed** | Fast (O(d×k)) | Fast (O(d)) | Medium (O(d×SV)) |
| **Small data** | Excellent | Good | Poor (needs much data) |
| **Large data** | Good | Excellent | Good (with SGD) |
| **High-dim sparse** | Excellent | Good (needs regularization) | Good (hinge loss works) |
| **Probability calibration** | Poor (overconfident) | Good | Poor (needs Platt scaling) |
| **Interpretability** | Feature likelihoods | Feature weights (coefficients) | Support vectors (less interpretable) |
| **Assumptions** | Independence (often violated) | Linear boundary | Linear boundary (or kernel) |
| **Memory** | Low (just counts) | Low (just weights) | High (stores support vectors) |

**When to choose which**:

**Naive Bayes**:
- Text classification with small training set
- Need extremely fast training
- High-dimensional sparse features (d > 10,000)
- Can tolerate overconfident probabilities

**Logistic Regression**:
- Need well-calibrated probabilities
- Enough training data available
- Interpretability of coefficients matters
- Balanced performance across metrics

**SVM**:
- Maximizing margin is important
- High-dimensional data with complex boundaries
- Don't need probabilities (or can calibrate)
- Sufficient computational resources

**Practical approach**:
1. Start with **Naive Bayes** (baseline, fast)
2. Try **Logistic Regression** (often better calibrated)
3. If needed, use **SVM with SGD** for large-scale (compromise)

---

### Q33: How would you extend Naive Bayes for multi-label classification (one document, multiple tags)?

**Answer**:

**Multi-label setup**: Each document can have multiple labels (tags, categories).

**Approach 1: One-vs-Rest (OvR) Naive Bayes**:
```python
from sklearn.multioutput import MultiOutputClassifier
from sklearn.naive_bayes import MultinomialNB

# Wrap NB in multi-output classifier
model = MultiOutputClassifier(MultinomialNB(alpha=1.0))
model.fit(X, Y)  # Y shape: (n_samples, n_labels)
Y_pred = model.predict(X_test)  # Binary matrix (sample × labels)
```

**Approach 2: Binary Relevance (train separate NB per label)**:
```python
n_labels = Y.shape[1]
models = []
for j in range(n_labels):
    model = MultinomialNB(alpha=1.0)
    model.fit(X, Y[:, j])
    models.append(model)

# Predict
Y_pred = np.column_stack([model.predict(X_test) for model in models])
```

**Evaluation metrics for multi-label**:
```python
from sklearn.metrics import (
    accuracy_score,           # Exact match
    hamming_loss,             # Fraction of wrong labels
    f1_score,                 # Micro/macro/macro-averaged F1
)

# Exact match (all labels correct)
exact_match = accuracy_score(Y_test, Y_pred)

# Hamming loss (lower is better)
hl = hamming_loss(Y_test, Y_pred)

# F1 scores
f1_micro = f1_score(Y_test, Y_pred, average='micro')  # Global
f1_macro = f1_score(Y_test, Y_pred, average='macro')  # Per-label average
f1_samples = f1_score(Y_test, Y_pred, average='samples')  # Per-sample average
```

**Challenges**:
- **Label correlation ignored**: "politics" and "government" often co-occur, but NB treats as independent
- **Class imbalance**: Some labels rare → need threshold adjustment per label
- **Solution**: Use classifier chains or probabilistic graph models (beyond NB)

---

### Q34: Discuss the theoretical justification for why Naive Bayes works well despite the independence assumption violation.

**Answer**:

**The puzzle**: NB assumes conditional independence, but real data has correlations. Yet NB often works well.

**Theoretical explanations**:

1. **Zhang (2004) "Optimality of Naive Bayes"**:
   - NB can be optimal even when independence assumption is violated
   - Condition: Ratios `P(x|y=c)` / `P(x|y=c')` are correctly ordered
   - **Key insight**: NB only needs **correct ranking**, not correct probabilities

2. **Asymptotic analysis**:
   - As n → ∞, NB posterior converges to:
     ```
     P(y|x) → argmax_y P(y) × Π true_marginal_P(xⱼ|y)
     ```
   - Even if joint P(x|y) ≠ Π P(xⱼ|y), the **marginals** P(xⱼ|y) are correct
   - Decision boundary can still be good if marginals capture essential information

3. **High-dimensional sparsity** (text):
   - In text, most word pairs never co-occur in same document
   - Effective independence: `P(xᵢ, xⱼ|y) ≈ 0 = P(xᵢ|y) × P(xⱼ|y) (= 0)`
   - Independence assumption approximately true for sparse data

4. **Bias-variance trade-off**:
   - NB has high bias (wrong assumption) but low variance (simple model)
   - For small n, low variance dominates → NB better than complex models
   - For large n, bias dominates → discriminative models (LR) better

**Empirical findings**:
- **Ranking** (AUC): NB often comparable to discriminative models
- **Probability calibration**: NB worse (overconfident)
- **High-dimensional sparse data**: NB can even outperform (less overfitting)

**Conclusion**: NB works because:
1. Correct **ranking** doesn't require correct joint distribution
2. **Marginals** P(xⱼ\|y) are correctly estimated
3. **Sparsity** makes independence approximately true
4. **Bias-variance**: Low variance helps with small data

---

### Q35: How would you handle concept drift in a Naive Bayes spam filter?

**Answer**:

**Concept drift**: Spam patterns change over time (new spam techniques).

**Detection**:
```python
# Monitor performance metrics over time
from sklearn.metrics import f1_score
import numpy as np

# Sliding window evaluation
window_size = 1000
f1_scores = []
for i in range(0, len(X_stream), window_size):
    X_batch = X_stream[i:i+window_size]
    y_batch = y_stream[i:i+window_size]
    y_pred = model.predict(X_batch)
    f1_scores.append(f1_score(y_batch, y_pred))

# Detect drift: f1 score drops > 10%
if len(f1_scores) > 1 and (f1_scores[-2] - f1_scores[-1]) > 0.1:
    print("Concept drift detected! Retraining...")
```

**Adaptation strategies**:

1. **Incremental retraining** (online learning):
   ```python
   from sklearn.naive_bayes import MultinomialNB
   model = MultinomialNB()
   model.partial_fit(X_init, y_init, classes=[0, 1])
   
   # Update with new data
   for X_batch, y_batch in data_stream:
       model.partial_fit(X_batch, y_batch)
   ```

2. **Sliding window**: Keep only recent N samples for training
   ```python
   window_X, window_y = [], []
   for X_new, y_new in data_stream:
       window_X.append(X_new)
       window_y.append(y_new)
       if len(window_X) > 10000:  # Keep last 10K
           window_X.pop(0)
           window_y.pop(0)
       model.fit(np.array(window_X), np.array(window_y))
   ```

3. **Ensemble of models**: Combine old and new models
   ```python
   # Weight recent model more
   y_pred = 0.3 * old_model.predict_proba(X) + 0.7 * new_model.predict_proba(X)
   ```

4. **Feature adaptation**: Update vocabulary periodically
   ```python
   from sklearn.feature_extraction.text import CountVectorizer
   # Retrain vectorizer on recent data to capture new words
   vectorizer = CountVectorizer(vocabulary=None)  # Learn new vocabulary
   ```

**Best practice**:
- Monitor OOV rate (new words)
- Monitor prediction confidence (drift if dropping)
- Retrain monthly or on drift detection
- Use ensemble during transition (old + new model)

---

## Scenario-Based Questions

### Q36: Spam filter with 99% accuracy, but users complain about spam in inbox. Diagnose.

**Answer**:

**Problem**: High accuracy but poor user experience.

**Diagnosis**: **Accuracy paradox** with class imbalance.

**Scenario**:
- 95% ham, 5% spam (imbalanced)
- Model predicts "ham" always → Accuracy = 95% (high!)
- But all spam goes to inbox → users unhappy

**Check metrics beyond accuracy**:
```python
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))
# Look at recall for spam class (likely near 0%)
```

**Solution**:
1. **Optimize for recall** (catch spam):
   ```python
   # Lower threshold for spam class
   proba = model.predict_proba(X_test)[:, 1]  # P(spam)
   y_pred = (proba >= 0.3).astype(int)  # Lower threshold
   ```

2. **Use F1-score or PR-AUC** (not accuracy):
   ```python
   from sklearn.metrics import f1_score, average_precision_score
   f1 = f1_score(y_test, y_pred, pos_label=1)  # Focus on spam
   ap = average_precision_score(y_test, proba)  # PR-AUC
   ```

3. **Adjust prior** (treat classes equally):
   ```python
   model = MultinomialNB(class_prior=[0.5, 0.5])  # Equal priors
   ```

**Key insight**: For spam filter, **recall for spam** is more important than accuracy. Aim for recall > 95%, even if precision drops.

---

### Q37: Text classifier has AUC=0.95 but log loss=2.5 (very high). Explain.

**Answer**:

**Diagnosis**: Good ranking (AUC) but poor probability calibration (log loss).

**Why this happens with Naive Bayes**:
1. **NB is overconfident**: Predictions near 0 or 1, but incorrect
2. **Log loss penalizes confident wrong predictions**:
   - True = 1, predict p=0.01 → log loss = -log(0.01) ≈ 4.6 (huge!)
3. **AUC only measures ranking**: Doesn't care about calibration

**Example**:
```
Sample 1: True=1, NB predicts P=0.99 → log loss = 0.01 (good)
Sample 2: True=1, NB predicts P=0.01 → log loss = 4.6 (terrible)
AUC might be 0.95 (ranking correct), but average log loss is high.
```

**Fix options**:

1. **Calibrate probabilities**:
   ```python
   from sklearn.calibration import CalibratedClassifierCV
   calibrated = CalibratedClassifierCV(
       base_estimator=model,
       method='sigmoid',
       cv=5
   )
   calibrated.fit(X_calib, y_calib)
   ```

2. **Use Logistic Regression** (better calibrated):
   ```python
   from sklearn.linear_model import LogisticRegression
   lr = LogisticRegression()
   lr.fit(X_train, y_train)  # Better calibrated probabilities
   ```

3. **Ignore log loss** (if only ranking matters):
   - Use AUC or PR-AUC for evaluation
   - Don't use probabilities for decision-making

**Bottom line**: NB is good for **ranking** (AUC) but bad for **calibrated probabilities** (log loss). Choose metric based on use case.

---

### Q38: Medical diagnosis: 1000 patients, 50 positive (5%). NB predicts all negative. Accuracy=95%, but useless. Fix.

**Answer**:

**Problem**: Model predicts majority class (negative) → high accuracy, zero recall.

**Why NB fails here**:
```
P(positive) = 0.05 (strong negative prior)
P(negative) = 0.95 (strong positive prior)
→ Model always predicts negative (higher prior)
```

**Solutions**:

1. **Adjust decision threshold** (lower to increase recall):
   ```python
   proba = model.predict_proba(X_test)[:, 1]  # P(positive)
   y_pred = (proba >= 0.2).astype(int)  # Lower threshold
   # Now recall will be higher (catch more positives)
   ```

2. **Equal priors** (ignore class imbalance):
   ```python
   model = GaussianNB(priors=[0.5, 0.5])  # Treat classes equally
   ```

3. **Cost-sensitive learning**:
   ```python
   # FN (missed disease) costs $10,000; FP (false alarm) costs $100
   # Lower threshold to minimize expected cost
   threshold = 0.1  # Very liberal (catch almost all)
   y_pred = (proba >= threshold).astype(int)
   ```

4. **Resampling** (if using discriminative model):
   - Oversample positive class (SMOTE)
   - Undersample negative class

5. **Use F1-score or MCC** (not accuracy):
   ```python
   from sklearn.metrics import f1_score, matthews_corrcoef
   f1 = f1_score(y_test, y_pred)  # Harmonic mean P&R
   mcc = matthews_corrcoef(y_test, y_pred)  # Balanced metric
   ```

**Business decision**: For medical diagnosis, **recall > 99%** is critical (don't miss any disease). Accept low precision (many false alarms) to ensure high recall.

---

## Cheat Sheet – Quick Answers

| Question | One-Line Answer |
|----------|----------------|
| What is Naive Bayes? | Generative classifier using Bayes' theorem + independence assumption |
| Why "naive"? | Assumes features conditionally independent given class (often violated) |
| Three variants? | Gaussian (continuous), Multinomial (counts), Bernoulli (binary) |
| Laplace smoothing? | Add-α to counts to prevent zero probabilities |
| Log probabilities? | Numerical stability (avoid underflow) via log transformation |
| MAP vs. MLE? | MAP adds prior (smoothing); MLE no prior (can have zeros) |
| Independence effect? | Overconfident probabilities; ranking often preserved (AUC okay) |
| When to use NB? | Text classification, small data, high-dim sparse features |
| When NOT to use? | Need calibrated probabilities, correlated features, complex interactions |
| NB vs. Logistic Regression? | NB: generative, fast, small data; LR: discriminative, calibrated, correlated features |
| Why NB is fast? | No iterative optimization; just counting statistics |
| Text preprocessing? | CountVectorizer for Multinomial NB; binary for Bernoulli NB |
| Decision boundary (Gaussian)? | Quadratic (if unequal variances); linear (if equal variances) |
| Calibration issue? | NB overconfident; calibrate with Platt scaling if needed |
| Multinomial vs. Bernoulli? | Multinomial uses counts; Bernoulli uses presence only |

---

## Final Advice for Interviews

1. **Start with intuition**: Explain Naive Bayes conceptually before math
2. **Derive Bayes' theorem**: Show P(y\|x) ∝ P(y) × P(x\|y)
3. **Explain independence assumption**: Why it's "naive" but works well
4. **Cover all variants**: Gaussian, Multinomial, Bernoulli – know when to use each
5. **Discuss calibration**: NB overconfident → when it matters
6. **Compare to Logistic Regression**: Generative vs. discriminative trade-offs
7. **Implement from scratch**: Show you understand the algorithm
8. **Text classification**: NB's killer application – explain why it works
9. **Handle edge cases**: Zero probabilities, smoothing, correlated features
10. **For senior roles**: Scaling, monitoring, concept drift, architectural decisions
