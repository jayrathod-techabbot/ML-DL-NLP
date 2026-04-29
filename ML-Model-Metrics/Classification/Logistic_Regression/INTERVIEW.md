# Logistic Regression – Interview Mastery

Curated interview questions ranging from Junior to Staff Engineer levels. Each includes a concise model answer.

---

## Junior Level (0–2 years experience)

### Q1: What is logistic regression and how does it differ from linear regression?

**Answer**:
- Logistic regression predicts **categorical outcomes** (binary or multi-class), while linear regression predicts **continuous values**.
- Logistic uses **sigmoid function** to squash outputs to [0, 1] probabilities.
- Loss functions differ: logistic uses **cross-entropy/log loss**, linear uses **mean squared error**.
- Logistic regression is a **classification** algorithm, not regression despite the name.

**Follow-up**: Why not use linear regression for classification? → Predictions can be <0 or >1, not probabilistic, sensitive to outliers.

---

### Q2: Explain the sigmoid function. What does it do?

**Answer**:
The sigmoid (logistic) function:
```
σ(z) = 1 / (1 + e^(-z))
```
- Maps any real number `z` to a value between 0 and 1.
- As `z → +∞`, σ(z) → 1; as `z → -∞`, σ(z) → 0.
- At `z = 0`, σ(z) = 0.5.
- In logistic regression, `z = w·x + b` is the linear combination; σ(z) is the predicted probability of Class 1.

---

### Q3: What is the decision boundary in logistic regression?

**Answer**:
The decision boundary is the set of points where:
```
w·x + b = 0  →  σ(w·x + b) = 0.5
```
- For binary classification, if σ(w·x + b) ≥ 0.5 → predict Class 1; else Class 0.
- In 2D, it's a **line**; in n-D, it's a **hyperplane**.
- The boundary is **linear** (straight), which is a key assumption.

---

### Q4: Define accuracy, precision, and recall in your own words.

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

### Q5: When would you use precision over recall, or vice versa?

**Answer**:

**Precision-focused** (minimize false positives):
- Spam detection (don't want good email marked spam)
- Legal accusations (innocent shouldn't be convicted)
- Drug testing (avoid false claims of drug use)

**Recall-focused** (minimize false negatives):
- Cancer screening (don't miss any cases)
- Fraud detection (don't let fraud slip through)
- Safety-critical systems (don't miss threats)

**Balanced**: F1-score when both matter equally.

---

### Q6: What is the F1-score and why is it the harmonic mean, not arithmetic mean?

**Answer**:
F1 = 2 × (Precision × Recall) / (Precision + Recall)

**Why harmonic mean?** It punishes large imbalances.
Example: P=1.0, R=0.1
- Arithmetic mean = 0.55 (looks decent)
- Harmonic mean (F1) = 0.18 (reveals poor balance)

Harmonic mean ensures **both precision and recall must be high** for a high F1.

---

### Q7: What does AUC-ROC measure and what does 0.5 mean?

**Answer**:
**AUC-ROC** measures the area under the **Receiver Operating Characteristic** curve, which plots True Positive Rate (Recall) vs. False Positive Rate at various thresholds.

- **AUC = 1.0**: Perfect classifier (separates classes perfectly).
- **AUC = 0.5**: Random guessing (curve is diagonal). Model has no discriminative power.
- **AUC < 0.5**: Worse than random (invert predictions to get >0.5).

Interpretation: AUC = probability that a random positive ranks higher than a random negative.

---

### Q8: What is log loss and why is it used?

**Answer**:
**Log loss** (cross-entropy loss):
```
LogLoss = - (1/N) Σ [y_i log(p_i) + (1-y_i) log(1-p_i)]
```
**Measures**: How far predicted probabilities are from true labels.

**Why log?** Penalizes confident wrong predictions exponentially:
- True = 1, predict p=0.99 → low loss
- True = 1, predict p=0.01 → high loss (≈ 4.6)

**Used for**: Models outputting probabilities; log loss is proper scoring rule encouraging well-calibrated probabilities.

---

### Q9: What's the difference between ROC-AUC and PR-AUC?

**Answer**:

**ROC-AUC**: Plots TPR vs. FPR across thresholds.
- Good when classes are balanced.
- TN-heavy; can be high even if model performs poorly on minority class.

**PR-AUC**: Plots Precision vs. Recall.
- Better when **positive class is rare** (imbalanced data).
- Focuses on performance on the positive class only.
- More sensitive to improvements in minority class detection.

**Rule**: If positive class < 10% or imbalanced → prefer PR-AUC.

---

### Q10: Why might accuracy be a misleading metric?

**Answer**:
**Accuracy paradox**: In imbalanced datasets, accuracy is high for a model that always predicts majority class.

Example: 99% negative, 1% positive.
- Model predicts "negative" always → Accuracy = 99%.
- But it never finds any positive cases → useless.

**Solution**: Use **F1-score, MCC, or balanced accuracy**.

---

## Mid Level (2–5 years experience)

### Q11: Derive the logistic regression loss function from maximum likelihood estimation.

**Answer**:

**Step 1**: Likelihood of N independent observations:
```
L(w) = Π [σ(x_i·w)]^y_i [1-σ(x_i·w)]^(1-y_i)
```
where σ(x_i·w) = P(y_i=1|x_i; w)

**Step 2**: Log-likelihood (easier to optimize):
```
ℓ(w) = Σ [y_i log(σ(x_i·w)) + (1-y_i) log(1-σ(x_i·w))]
```

**Step 3**: Negative log-likelihood (loss to minimize):
```
loss(w) = -ℓ(w) = - Σ [y_i log(p_i) + (1-y_i) log(1-p_i)]
```
This is **log loss**.

Maximizing likelihood ⇔ minimizing negative log-likelihood.

---

### Q12: How do you handle class imbalance in logistic regression?

**Answer**:

**Strategies**:

1. **Class weights**: `class_weight='balanced'` in sklearn → inversely proportional to class frequencies.
   - Model penalizes misclassification of minority class more.

2. **Resampling**:
   - **Oversample** minority class (SMOTE)
   - **Undersample** majority class
   - Trade-offs: Oversampling → overfitting; Undersampling → information loss

3. **Threshold tuning**: Lower threshold to increase recall on minority class.

4. **Evaluation metrics**: Don't use accuracy; use **F1, PR-AUC, MCC**.

5. **Synthetic data generation**: SMOTE creates synthetic minority samples in feature space.

**When to choose what**:
- Data abundant → undersample majority
- Data scarce → oversample minority (SMOTE)
- Need calibrated probabilities → class weights (no data modification)

---

### Q13: What is regularization in logistic regression and why is it important?

**Answer**:

**Regularization** adds penalty to loss to prevent overfitting:

**L1 (Lasso)**:
```
Loss = LogLoss + λ Σ |w_i|
```
- Drives some weights to **exactly zero** → feature selection.

**L2 (Ridge)**:
```
Loss = LogLoss + λ Σ w_i²
```
- Shrinks all weights toward zero but never exactly zero → handles multicollinearity.

**Elastic Net**: Combination of L1 + L2.

**Why important**:
- Prevents overfitting, especially with many features or small N.
- Improves generalization → higher test metrics.
- L1 gives sparse, interpretable models.

**Choosing λ**: Use cross-validation (e.g., `LogisticRegressionCV`).

---

### Q14: How would you interpret the coefficients of a logistic regression model?

**Answer**:

Coefficient `w_j` represents the **change in log-odds** per unit increase in feature `x_j`:
```
log( P(y=1|x) / P(y=0|x) ) = w₀ + w₁x₁ + w₂x₂ + ...
```

**Interpretation**:
- **Sign**: Positive → increases probability of class 1; Negative → decreases.
- **Magnitude**: After scaling, larger |w| → more important feature.
- **Odds ratio**: `exp(w_j)` = multiplicative change in odds for 1-unit increase in `x_j`.
  - Example: w_j = 0.5 → exp(0.5) ≈ 1.65 → odds increase by 65% per unit.

**Caution**: Coefficients are **conditional** on other features (multicollinearity distorts interpretation).

---

### Q15: What's the difference between the probability output and the class prediction?

**Answer**:

**Probability output** (`predict_proba`): Value in [0, 1] representing model's confidence.
- Continuous; reflects uncertainty.
- Used for ranking, cost-sensitive decisions, calibration.

**Class prediction** (`predict`): Discrete label (0 or 1) at threshold (default 0.5).
- Binary decision.
- Threshold can be adjusted based on business needs.

**Example**: `p=0.51` → class=1 (at threshold 0.5), but confidence is low. If FN cost is high, we might lower threshold to 0.3 to capture more positives.

---

### Q16: How do you evaluate logistic regression on imbalanced data?

**Answer**:

**Avoid**: Accuracy (misleading).

**Use**:

1. **Confusion matrix** – inspect all 4 cells, especially minority class.
2. **Precision, Recall, F1-score** – class-wise (use `average='binary'` or `'weighted'`).
3. **PR-AUC (Average Precision)** – better than ROC-AUC for imbalance.
4. **MCC (Matthews Correlation Coefficient)** – balanced measure [-1, 1].
5. **Cohen's Kappa** – accounts for chance agreement.
6. **Balanced Accuracy** = (Recall + Specificity) / 2.

Also:
- **Stratified CV** to maintain imbalance in folds.
- **Class weights** or **resampling** during training.

---

### Q17: When would you choose L1 over L2 regularization?

**Answer**:

**Choose L1 (Lasso) when**:
- **Feature selection needed**: Want sparse model (some coefficients exactly zero).
- **High-dimensional data** (p >> n, e.g., text, genomics).
- Interpretability is critical → only keep important features.
- Suspect many irrelevant features.

**Choose L2 (Ridge) when**:
- All features are believed relevant.
- Handling **multicollinearity** (correlated features).
- Need stable coefficient estimates.
- p ≈ n or n > p.

**Elastic Net** (L1+L2) when:
- Want sparsity but also handle correlated features.
- p >> n with groups of correlated variables.

---

### Q18: What is cross-entropy and how does it relate to logistic regression?

**Answer**:

**Cross-entropy** measures difference between two probability distributions:
- True label distribution (one-hot: y_i = 1 for true class, 0 others)
- Predicted probability distribution (p_i from model)

For binary classification:
```
Cross-Entropy = - [y_i log(p_i) + (1-y_i) log(1-p_i)]
```

**Relation to logistic regression**: The loss function **is** the binary cross-entropy (negative log-likelihood).

**Why cross-entropy?**
- Penalizes confident wrong predictions heavily.
- Proper scoring rule: minimized when predicted probabilities match true probabilities.
- Convex → gradient descent converges to global optimum.

---

### Q19: How do you determine the optimal threshold for classification?

**Answer**:

**Method 1: F1-score maximization**
```python
from sklearn.metrics import f1_score
thresholds = np.arange(0.1, 1.0, 0.05)
f1_scores = [f1_score(y_test, y_proba >= t) for t in thresholds]
best_threshold = thresholds[np.argmax(f1_scores)]
```

**Method 2: Cost-based** (if costs known):
```
Expected Cost(t) = C_FP × FP(t) + C_FN × FN(t)
Choose t minimizing cost.
```

**Method 3: Youden's J statistic**:
```
J = Recall + Specificity - 1
Choose t maximizing J.
```

**Method 4: Business SLA** (e.g., recall must be ≥ 0.95 → choose lowest threshold achieving that).

Never optimize threshold on test set; use validation set.

---

### Q20: What's the difference between `predict_proba` and `decision_function`?

**Answer**:

**`predict_proba`**: Returns calibrated probabilities P(class | features). For binary: `[P(class 0), P(class 1)]`. Uses sigmoid.

**`decision_function`**: Returns **raw logit** (distance from decision boundary): `z = w·x + b`.

**Relationship**: `p = 1 / (1 + exp(-z))`.

**When to use decision_function**:
- When you only need ranking (AUC computed efficiently).
- When setting custom threshold (convert to probability via sigmoid).
- Faster than probability computation (skips sigmoid).

---

## Senior Level (5+ years experience)

### Q21: Prove that logistic regression loss is convex.

**Answer**:

**Goal**: Show negative log-likelihood `ℓ(w)` is convex in `w`.

**Loss function**:
```
ℓ(w) = -Σ [y_i log(σ(z_i)) + (1-y_i) log(1-σ(z_i))]
```
where `z_i = x_i·w`, and `σ(z) = 1/(1+e^{-z})`.

**Step 1**: Derivative of sigmoid:
```
σ'(z) = σ(z)(1 - σ(z))
```

**Step 2**: Gradient of loss for one sample:
```
∇ℓ_i(w) = (σ(z_i) - y_i) x_i
```
(Standard derivation via chain rule.)

**Step 3**: Hessian:
```
H = X^T S X
```
where `S` is diagonal matrix with entries `σ(z_i)(1-σ(z_i))` ∈ (0, 0.25].

Since `S` is positive semi-definite (diagonal with positive entries), and `X^T S X` is PSD for any `X`, **Hessian is PSD**.

**Conclusion**: Loss function is convex (no local minima, only global minimum). Gradient descent converges to optimum.

---

### Q22: How would you handle a dataset where the true decision boundary is non-linear?

**Answer**:

**Options**:

1. **Feature engineering**:
   - Add polynomial features: `PolynomialFeatures(degree=d)`
   - Add interaction terms: `x1*x2`
   - Add splines or basis expansions

2. **Kernel trick** (mapped to higher-dimensional space implicitly):
   - **Kernel logistic regression** (less common, optimization harder)
   - Switch to **SVM with RBF kernel** (easier kernelization)

3. **Switch to non-linear models**:
   - **Random Forest / XGBoost** – naturally handle nonlinearity
   - **Neural networks** – universal approximators

4. **Generalized Additive Models (GAMs)**:
   - Keep interpretability, model non-linear per-feature effects:
   `g(E[Y]) = β₀ + f₁(x₁) + f₂(x₂) + ...`

**Trade-off**: Logistic regression is **interpretable**; non-linear models are **black boxes**. If business requires explanations (e.g., credit lending), stick with feature-engineered LR over complex models.

**Diagnostic**: Plot residuals vs. predicted; pattern in residuals indicates non-linearity.

---

### Q23: Explain how you'd calibrate a logistic regression model that's poorly calibrated.

**Answer**:

**Calibration check**: Reliability diagram (predicted probability bins vs. actual fraction).

**Methods**:

1. **Platt Scaling** (logistic calibration):
   - Train a second logistic regression on `(original_prediction, true_label)`.
   - Maps raw scores to better probabilities.
   - Works well for SVM outputs; less needed for LR (already sigmoid).

2. **Isotonic Regression**:
   - Non-parametric, more flexible.
   - Can overfit with small data; use with caution.
   - `IsotonicRegression()` in sklearn.

**Procedure**:
```
1. Split data: train → model; calibration_set → calibrator
2. Fit model on train
3. Get predictions on calibration set
4. Fit calibrator (Platt/Isotonic) on (predictions, true_labels)
5. Evaluate on test: apply model then calibrator
```

**Caution**: Calibration set must be separate from training and test sets to avoid optimistic bias.

---

### Q24: Derive the gradient and Hessian for logistic regression.

**Answer**:

**Notation**: `z_i = w^T x_i`, `σ_i = σ(z_i)`, loss `ℓ(w) = -Σ [y_i log σ_i + (1-y_i) log(1-σ_i)]`

**Gradient**:
```
∂ℓ/∂w = Σ (σ_i - y_i) x_i
```
**Derivation**:
- ∂σ_i/∂w = σ_i(1-σ_i) x_i
- ∂(y_i log σ_i)/∂w = y_i/σ_i × σ_i(1-σ_i) x_i = y_i(1-σ_i) x_i
- ∂((1-y_i) log(1-σ_i))/∂w = -(1-y_i)/(1-σ_i) × σ_i(1-σ_i) x_i = - (1-y_i)σ_i x_i
- Sum: `(y_i(1-σ_i) - (1-y_i)σ_i) = y_i - σ_i`

**Hessian**:
```
H = Σ σ_i(1-σ_i) x_i x_i^T = X^T S X
```
where `S` is diagonal matrix with `σ_i(1-σ_i)` on diagonal.

Since `σ_i(1-σ_i) > 0` and bounded by 0.25, Hessian is positive semi-definite → convex.

---

### Q25: Explain the relationship between logistic regression and maximum likelihood estimation.

**Answer**:

**Connection**: Logistic regression parameters are estimated by **maximizing the likelihood** of observing the given data.

**Likelihood** `L(w)` = probability of data given parameters:
```
L(w) = Π_i P(y_i | x_i; w)
      = Π_i σ(w^T x_i)^y_i (1-σ(w^T x_i))^(1-y_i)
```

**Log-likelihood** `ℓ(w)` = log(L(w)):
```
ℓ(w) = Σ [y_i log σ(w^T x_i) + (1-y_i) log(1-σ(w^T x_i))]
```

**Maximizing ℓ(w)** ⇔ **minimizing negative log-likelihood** (cross-entropy loss).

**Why MLE?**
- Statistically efficient (asymptotically minimum variance)
- Consistent estimator (converges to true parameters as N→∞)
- probabilistically principled: finds parameters that make observed data most probable.

---

### Q26: What is the "rare events" or "separability" problem in logistic regression?

**Answer**:

**Perfect separation**: When a linear combination of features perfectly predicts the outcome.

**Example**: If ∃ `w` s.t. `w^T x_i > 0` for all `y_i=1` and `< 0` for all `y_i=0`.

**Consequence**: MLE does not exist (coefficients diverge to ±∞ to maximize likelihood).

**Symptoms**:
- sklearn: `ConvergenceWarning: lbfgs failed to converge`
- Coefficients extremely large (|w| > 10–100)

**Detection**:
- Check if any feature perfectly predicts target (using contingency tables).
- Check coefficient magnitudes.
- Use `check_convergence=False` to see final coefficients.

**Solutions**:
1. **Add L2 regularization** (default in sklearn is L2 via `penalty='l2'`) → penalizes large coefficients, ensures finite solution.
2. **Remove perfectly predictive feature**.
3. **Use Firth's bias-reduced logistic regression** (penalized likelihood).
4. **Bayesian logistic regression** (with informative priors).

---

### Q27: How does logistic regression handle multi-class classification?

**Answer**:

**Two approaches**:

1. **One-vs-Rest (OvR)**:
   - Train K binary classifiers (one per class).
   - Each classifier `k` learns: class k vs. all others.
   - Prediction: Choose class with highest `p_k` (probability).
   - Simple, works well if classes roughly balanced.

2. **Multinomial (Softmax Regression)**:
   - Single model with `K` sets of coefficients: `w_1, w_2, ..., w_K`.
   - Probability for class k:
   ```
   P(y=k|x) = exp(w_k^T x) / Σ_j exp(w_j^T x)
   ```
   - Loss: Cross-entropy over all classes simultaneously.
   - More principled; models class competition directly.

**Implementation**:
```python
LogisticRegression(multi_class='multinomial', solver='lbfgs')
# or
LogisticRegression(multi_class='ovr', solver='liblinear')
```

**When to choose**:
- **OvR**: Simple, works for many classes, some solvers only support OvR.
- **Multinomial**: Classes mutually exclusive and exhaustive; better calibration.

---

### Q28: What is the impact of outliers on logistic regression?

**Answer**:

**Impact**:
- Logistic regression **more robust** to outliers than linear regression because sigmoid bounds output ∈ [0, 1].
- However, extreme `x` values can produce extreme `z`, driving `σ(z)` → 0 or 1 with high confidence.
- These points have **small gradient magnitude** (σ(1-σ) ≈ 0) → contribute little to loss/gradient → **influence** the fit less than in linear regression.
- But high-leverage points far from decision boundary can still shift boundary if many such points.

**Comparison**:
- Linear regression: Outliers in `y` direction greatly affect fit (squared loss).
- Logistic: Outliers in `x` direction less problematic due to bounded influence via sigmoid derivative.

**Detection**:
- Cook's distance adapted for logistic regression.
- Leverage scores: `h_ii = x_i^T (X^T W X)^{-1} x_i`.
- Points with very high leverage and large residuals → remove or robustify.

**Mitigation**:
- Use **robust scaler** (median & IQR) instead of standard scaler.
- Remove extreme outliers after EDA.
- Use **Huber loss** variant (less common).

---

### Q29: How would you implement logistic regression from scratch?

**Answer**:

**Algorithm**: Batch Gradient Descent

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def logistic_regression_sgd(X, y, lr=0.01, epochs=1000, lambda_val=0.0):
    n, p = X.shape
    w = np.zeros(p)
    
    for epoch in range(epochs):
        z = X @ w
        p_pred = sigmoid(z)
        
        # Gradient (with L2 penalty)
        gradient = X.T @ (p_pred - y) / n + (lambda_val / n) * w
        w -= lr * gradient
        
        # Optional: compute loss for monitoring
        loss = -np.mean(y*np.log(p_pred+1e-15) + (1-y)*np.log(1-p_pred+1e-15))
        
    return w
```

**Key components**:
1. **Forward pass**: Compute probabilities `p = σ(Xw)`.
2. **Loss**: Cross-entropy (with epsilon to avoid log(0)).
3. **Gradient**: `∇ = X^T(p - y)/N + λw/N` (for L2).
4. **Update**: `w ← w - lr × ∇`.
5. **Convergence**: Monitor loss; stop when change < ε.

**Variants**:
- **SGD**: Use mini-batches.
- **Newton-Raphson/IRLS**: Uses Hessian for faster convergence (2nd-order method).
- **Coordinate descent**: For L1 penalty.

---

### Q30: What are the assumptions of logistic regression?

**Answer**:

1. **Binary outcome** (for binary LR) or **multinomial** (for multinomial).
2. **Independence of observations** (no repeated measures; use GEE if violated).
3. **Linearity of log-odds**:
   ```
   log(P/(1-P)) = w·x  (linear in parameters)
   ```
   - Continuous features should have linear relationship with log-odds.
   - Test with Box-Tidwell or examine residuals.
4. **Absence of perfect multicollinearity**:
   - No exact linear relationships among features.
   - High multicollinearity inflates coefficient variance.
5. **Large sample size**:
   - Asymptotic properties; rule of thumb: ≥ 10 events per predictor variable (EPV).
   - Fewer events → need regularization.
6. **No outliers/influential points** (robustness assumption).
7. **Correctly specified model**:
   - No omitted variable bias.
   - No irrelevant variables (can hurt efficiency).
8. **No measurement error in independent variables** (classical assumption).

**Checking**:
- Linearity: Plot log-odds vs. continuous features, add polynomial terms if curved.
- Influential points: Cook's distance, leverage scores.
- Multicollinearity: VIF.

---

## Staff Engineer Level (Architectural & Strategic)

### Q31: Compare logistic regression to tree-based models (Random Forest, XGBoost) for a tabular classification problem. When would you choose LR?

**Answer**:

**Logistic Regression Advantages**:
| Aspect | Logistic Regression | Tree-Based |
|--------|--------------------|------------|
| **Interpretability** | Coefficients → clear feature importance and direction | Feature importance (gain) but not direction; ensemble is black box |
| **Speed** | Fast training and inference (linear) | Slower (many trees) |
| **Data size** | Scales to large N (uses SGD) | Can handle but memory-intensive |
| **Feature types** | Requires numeric features, scaling | Handles mixed types, missing values |
| **Non-linearity** | Only linear boundaries (unless engineered) | Captures complex interactions automatically |
| **Overfitting** | Less prone with regularization | Can overfit if not tuned (deep trees) |
| **Probability calibration** | Well-calibrated (if correctly specified) | Often uncalibrated; needs Platt/isotonic |
| **Production** | Simple, small model, easy to explain | Larger artifact, harder to audit |

**Choose LR when**:
- **Interpretability required**: Regulatory (finance, healthcare), debugging, stakeholder trust.
- **Linear relationship** likely (e.g., credit scoring via credit bureau scores).
- **Real-time inference** with strict latency (LR is dot-product).
- **Data small/medium**, features few–moderate (< 100).
- **Baseline model**: Quick sanity check before complex models.
- **Online learning**: SGD variant (sklearn.partial_fit) possible.

**Choose tree-based when**:
- Complex non-linear relationships.
- Mixed data types (categorical + numeric).
- Missing values (tree splits can handle).
- Interactions unknown (trees discover automatically).

**Hybrid**: Use LR as baseline; if tree-based outperforms significantly, consider if complexity justified.

---

### Q32: Design an A/B test comparing a logistic regression model to the current rule-based system. What metrics will you track and why?

**Answer**:

**Test setup**:
```
Group A (control): Rule-based system (current)
Group B (treatment): Logistic regression model
Random assignment of traffic (e.g., 50/50)
Duration: 2–4 weeks (account for weekly seasonality)
```

**Primary metrics** (business KPIs):
1. **Conversion rate** (or relevant business outcome)
   - Example: Fraud detection → fraud capture rate
   - Why: Direct business impact

2. **False positive rate** (or false negative rate)
   - Example: Spam → FP rate (good email marked spam) affects user experience
   - Why: Cost of errors often asymmetric

3. **User engagement/satisfaction**
   - Example: Complaint rates, support tickets
   - Why: Model errors affect user trust

**Secondary technical metrics** (monitor health):
4. **Model-specific**: F1-score, AUC (on holdout set from treatment traffic)
   - Why: Ensure model performs as expected in production

5. **Latency**: P50, P99 response time
   - Why: LR should be fast; if slower, UX degrades

6. **Coverage**: % of requests with prediction (vs. fallback)
   - Why: Ensure no downtime or errors

**Statistical considerations**:
- **Power analysis**: Ensure enough samples to detect minimum detectable effect (e.g., 1% lift in conversion).
- **Multiple testing correction**: If testing multiple metrics, use Bonferroni or false discovery rate.
- **Segment analysis**: Check metrics by user segment (new vs. returning, region) – LR might perform differently.
- **Guardrail metrics**: Ensure model doesn't harm critical KPIs (e.g., revenue drops).

**Decision rule**:
- Treatment wins if primary metric improves by ≥ δ with p < 0.05
- Also check guardrail metrics didn't degrade beyond threshold.

---

### Q33: How would you monitor logistic regression model performance in production?

**Answer**:

**Monitoring layers**:

1. **Data drift** (feature distribution shift):
   - Population Stability Index (PSI) for each feature.
   - KS-test for continuous features.
   - χ² test for categorical.
   - Alert if PSI > 0.2 (significant drift).

2. **Performance drift** (label available with delay):
   - Track **precision, recall, F1** on recently labeled data (e.g., fraud confirmed next day).
   - Plot rolling window metrics (last 7d vs. training baseline).
   - Expected drop? Re-train threshold? Flag for retraining.

3. **Prediction distribution**:
   - Histogram of predicted probabilities.
   - Shift from training distribution? (e.g., all probabilities near 0.5 → model uncertain → feature issue)

4. **Calibration** (if probabilities used):
   - Reliability plot on delayed labels.
   - Brier score over time.
   - Miscalibration → need recalibration.

5. **System health**:
   - Inference latency (p50, p99)
   - Error rate (API failures)
   - Coverage (fraction of requests successfully scored)

6. **Business metrics**:
   - Conversion rate, fraud capture rate, etc.
   - Track alongside model metrics to detect business impact.

**Alerting**:
- Set thresholds (e.g., F1 drops > 5% from baseline).
- Automated alerts to ML engineer + business owner.

**Retraining strategy**:
- Scheduled (monthly)
- On performance drift (F1 ↓ 5%)
- On data drift (PSI > 0.2 for key features)

**Tools**: Prometheus + Grafana for metrics; MLflow or custom dashboard.

---

### Q34: Discuss the trade-offs between L1 and L2 regularization in logistic regression from an operational perspective.

**Answer**:

**L1 (Lasso)**:
- **Effect**: Drives some coefficients to exactly zero → sparse model.
- **Operational pros**:
  - Smaller model size (fewer non-zero weights).
  - Faster inference (fewer multiplications).
  - Improved interpretability (only important features kept).
- **Operational cons**:
  - Less stable: correlated features → arbitrary selection among them.
  - Hyperparameter `λ` more sensitive: need careful CV.
  - Non-differentiable at zero → optimization slightly slower (coordinate descent needed).

**L2 (Ridge)**:
- **Effect**: Shrinks coefficients toward zero but keeps all.
- **Operational pros**:
  - More stable: correlated features kept with similar weights.
  - Differentiable → can use efficient solvers (lbfgs, sag).
  - Well-understood convergence properties.
- **Operational cons**:
  - All features retained → model size larger.
  - Slightly slower inference (dot-product with full weight vector).

**Elastic Net** (L1 + L2):
- **Pros**: Sparsity + stability with correlated features.
- **Cons**: Two hyperparameters (λ₁, λ₂) → more CV complexity.

**Production choice**:
- If feature count high (thousands) and sparsity needed → **L1** (or Elastic Net).
- If interpretability less critical and features correlated → **L2**.
- If moderate features (< 100) and want robust performance → start with **L2**.

**Implementation note**: `LogisticRegression(penalty='l1', solver='saga')` for L1; `penalty='l2'` default.

---

### Q35: How do you handle categorical variables in logistic regression?

**Answer**:

**Methods**:

1. **One-Hot Encoding (Dummy variables)**:
   - For nominal categories: create K-1 binary columns (reference category).
   - Example: color {red, green, blue} → columns `is_green`, `is_blue` (red is baseline).
   - **Pitfall**: High cardinality → curse of dimensionality; consider grouping rare categories.

2. **Ordinal encoding** (if ordered):
   - Encode as integers (e.g., low=1, medium=2, high=3).
   - Assumes linear relationship with log-odds (often false).

3. **Target encoding (mean encoding)**:
   - Replace category with mean target value for that category.
   - **Risk**: Data leakage → need proper cross-validation (use only training fold statistics).
   - Effective for high-cardinality features.

4. **Frequency encoding**:
   - Replace with category frequency in training data.
   - Captures prevalence information.

**Best practice**:
```
Pipeline(steps=[
    ('cat_encoder', OneHotEncoder(handle_unknown='ignore', min_frequency=0.01)),
    ('scaler', StandardScaler(with_mean=False)),  # sparse-friendly
    ('clf', LogisticRegression(penalty='l2', solver='saga'))
])
```

**High-cardinality**: Use **hashing trick** or **embedding** (if neural architecture).

---

### Q36: What would you do if logistic regression coefficients have opposite signs from domain knowledge?

**Answer**:

**First**: Verify data and code:
- Check features are correctly defined (not inverted).
- Check encoding (e.g., one-hot reference category).
- Check for multicollinearity causing sign instability.
- Check for data leakage (target leakage features).

**If coefficients genuine**:
1. **Domain knowledge incomplete or context changed**.
   Example: In credit scoring, "high income" normally negative coefficient for default (good), but if trained on subprime population, high income might correlate with high debt → positive coefficient.

2. **Simpson's paradox**:
   - Overall trend opposite of subgroup trend.
   - Check stratified coefficients or add interaction terms.

3. **Feature interactions missing**:
   - Main effect may be negative, but interaction with another feature positive.
   - Solution: Add `x1 * x2` interaction term.

4. **Non-linear relationship**:
   - Linear assumption violated.
   - Solution: Add polynomial term or bin feature.

5. **Data quality issues**:
   - Outliers skewing relationship.
   - Measurement error in features.

6. **Model misspecification**:
   - Omitted variable bias → coefficients absorb effect of missing feature.
   - Solution: Add relevant feature.

**Action**: Collaborate with domain expert to diagnose; consider adding interaction terms or switching to a flexible model that captures non-linearities.

---

### Q37: Compare logistic regression to neural networks for classification. When is LR still the right choice?

**Answer**:

**Logistic Regression**:
- Linear model → linear decision boundary (unless features engineered)
- Interpretable coefficients.
- Fast training, minimal hyperparameters.
- Well-suited for low-dimensional, linear-separable problems.
- Naturally outputs probabilities (sigmoid).

**Neural Network (single layer = logistic regression)**:
- Single neuron = logistic regression.
- Multi-layer → universal approximator, non-linear boundaries.
- Requires more data, careful tuning, more compute.
- Less interpretable (especially deep nets).

**When choose LR over NN**:
1. **Data size small** – LR less prone to overfitting, NN needs lots of data.
2. **Interpretability required** – Regulatory (EU GDPR "right to explanation").
3. **Baseline** – Establish simple benchmark before complex models.
4. **Low-dimensional, linear problem** – e.g., credit scorecard with ~20 well-engineered features.
5. **Resource constraints** – Edge devices, mobile; LR can be implemented as simple dot-product.
6. **Probability calibration needed** – LR naturally calibrated (if correct); NN often uncalibrated.
7. **Online learning** – LR with SGD easily updates incrementally; NN requires careful batch management.

**When choose NN**:
- Complex patterns (images, text, sequences).
- Many features, non-linear interactions unknown.
- Sufficient data (10K+ samples).
- Accuracy paramount, interpretability secondary.

**Note**: Modern practice: Try LR as baseline; if NN significantly better and complexity affordable → use NN.

---

## Scenario-Based Questions

### Q38: Fraud detection – 0.1% fraud rate. Model has 95% recall but 5% precision. Is this good?

**Answer**:

**Context**: Imbalanced (0.1% fraud), Recall=0.95 (caught 95% of fraud), Precision=0.05 (only 5% of flagged transactions are fraud).

**Analysis**:
- **Recall excellent** – caught nearly all fraud, critical if fraud loss is high.
- **Precision poor** – investigators overwhelmed (95% false alarms).

**Business impact**:
If daily transactions = 1M:
- Fraud cases ≈ 1,000/day
- Model flags ≈ 1,000 / 0.05 = 20,000/day
- False positives = 19,000 → investigation cost huge.

**Question**: Is investigation cost worth catching 950 true frauds?

**Decision**:
- If fraud loss >> investigation cost → keep threshold lower (higher recall).
- If investigation capacity limited → raise threshold (improve precision, sacrifice some recall).

**Better metric**: **F2-score** (β=2, recall-weighted) or **cost-based optimization**.

**Action**: Compute expected cost:
```
Cost = C_FN × FN + C_FP × FP
Choose threshold minimizing cost.
```

---

### Q39: Medical test – Disease prevalence 1%. Test has 99% accuracy, 99% sensitivity, 99% specificity. If patient tests positive, what's probability they have disease?

**Answer**:

**This is Bayes' theorem application**.

**Given**:
- Prevalence (base rate): P(D) = 0.01
- Sensitivity (Recall): P(+|D) = 0.99
- Specificity: P(-|¬D) = 0.99 → FPR = 1 - 0.99 = 0.01

**Want**: PPV = P(D|+) = ?

Bayes:
```
P(D|+) = P(+|D) P(D) / [P(+|D) P(D) + P(+|¬D) P(¬D)]
       = (0.99 × 0.01) / (0.99×0.01 + 0.01×0.99)
       = 0.0099 / (0.0099 + 0.0099)
       = 0.5
```

**Answer**: Despite 99% accuracy, PPV = **50%**.

**Key insight**: Base rate fallacy – with rare disease, even excellent test yields many false positives.

**Action**: Confirm with second test before treatment.

---

### Q40: Model has high training AUC (0.99) but test AUC (0.65). Diagnose.

**Answer**:

**Diagnosis**: Severe overfitting or data leakage.

**Checklist**:
1. **Data leakage**: Test data information leaked into training?
   - Feature engineering applied before split?
   - Target leakage (features derived from target)?
   - Fix: Re-split properly, re-engineer features within cross-validation.

2. **Overfitting**:
   - Model too complex (many features, high-degree polynomials).
   - Insufficient regularization (λ too small).
   - Small training set.
   - Fix: Increase regularization, reduce features, get more data, use early stopping.

3. **Distribution shift**:
   - Train/test from different populations (time, geography).
   - Covariate shift: Test feature distribution differs.
   - Fix: Domain adaptation, retrain on more representative data.

4. **Label leakage in test**:
   - Test labels noisy or wrong?
   - Check manual review of misclassified samples.

**Steps**:
- Perform proper cross-validation (not single train-test split).
- Check feature distributions train vs. test (KS-test, PSI).
- Simplify model (drop to LR without interactions) – if test AUC improves → overfitting.
- Use learning curves (train vs. validation loss) to confirm.

---

## Cheat Sheet – Quick Answers

| Question | One-Line Answer |
|----------|----------------|
| What is logistic regression? | Linear model + sigmoid → binary classification probabilities |
| Loss function? | Cross-entropy (negative log-likelihood) |
| Decision boundary? | Linear hyperplane: w·x + b = 0 |
| How to handle imbalance? | Class weights, resampling, PR-AUC/F1 metrics |
| Regularization types? | L1 (sparse), L2 (shrink), Elastic Net (both) |
| Interpret coefficients? | Sign → direction; magnitude (after scaling) → importance; exp(coef) → odds ratio |
| L1 vs L2? | L1 for feature selection; L2 for multicollinearity |
| Multi-class? | One-vs-Rest or Multinomial (softmax) |
| Why F1 over accuracy? | F1 balances precision & recall; accuracy fails on imbalance |
| What does AUC 0.5 mean? | Random guessing; no discriminative power |
| Threshold not 0.5? | Optimize F1 or cost on validation set |
| Calibrate probabilities? | Platt scaling or isotonic regression |
| Overfitting signs? | Train metrics >> test metrics |
| Underfitting signs? | Both train & test metrics low |
| Check assumptions? | Linearity of log-odds, independence, large sample |

---

**Final advice for interviews**:
1. Start with intuitive explanation, then mathematical.
2. Connect metric to business context.
3. Acknowledge trade-offs; no free lunch.
4. Mention implementation (sklearn functions) when relevant.
5. For senior roles, discuss scalability, monitoring, production concerns.
