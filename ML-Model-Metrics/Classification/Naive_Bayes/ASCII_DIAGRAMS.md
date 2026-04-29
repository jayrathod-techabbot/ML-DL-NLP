# Naive Bayes – Visual Logic (ASCII Diagrams)

## 1. Bayes' Theorem Flow Diagram

```
                    BAYES' THEOREM
                    ==============

        P(y|x) = P(x|y) × P(y) / P(x)
        
              [Prior]    [Likelihood]    [Evidence]
                 |            |              |
                 v            v              v
                 
        P(y)  --------->  P(x|y)  ------>  P(x)  = Σ P(x|y)P(y)
         |                  |                  |
         |                  |                  |
         +------------------+------------------+
                            |
                            v
                    P(y|x) = Posterior
                            |
                            v
                    Decision: argmax P(y|x)
```

**Explanation**: Naive Bayes computes the posterior probability by combining prior knowledge P(y) with likelihood P(x|y), normalized by evidence P(x).

---

## 2. Probability Distribution Visualization – Gaussian Likelihoods

### Gaussian NB: Feature Likelihood per Class
```
Probability Density
   │
 1 │         Class 0 (μ=2, σ=0.5)
   │        ╱‾‾‾╲
   │       ╱     ╲
 0.8│     ╱       ╲
   │    ╱         ╲
 0.6│   ╱           ╲
   │  ╱             ╲
 0.4│ ╱               ╲
   │╱                 ╲
 0.2│                   ╲        Class 1 (μ=5, σ=1.0)
   │                    ╲      ╱‾‾‾‾‾‾‾╲
 0 │                     ╲    ╱         ╲
   ┼────────────────────────╲╱───────────╲──────> x
   0    1    2    3    4    5    6    7    8

P(x|y=0) = N(x; μ₀, σ₀²)
P(x|y=1) = N(x; μ₁, σ₁²)

Prediction: P(y=1|x) ∝ P(x|y=1) × P(y=1)
```

**Key points**:
- Each feature modeled as Gaussian per class
- Overlap region → uncertain predictions
- Clear separation → high confidence

---

## 3. Decision Boundary for Gaussian NB (Quadratic)

### Why Quadratic? 
Gaussian NB decision boundary is **non-linear** (quadratic) because:
```
P(y|x) ∝ P(y) × Π (1/σ_y) exp(-(x-μ_y)²/(2σ²))
log P(y|x) = log P(y) - Σ [(x_j-μ_yj)²/(2σ²_yj) + log(σ_yj)]
```
The squared terms create **quadratic** decision boundary.

### Visualization (2D features)
```
Feature X2
   ^
   |                       Class 1
   |                       ·   ·   ·
   |                  ·          ·
   |              ·                 ·
   |           ·   ↗ Quadratic     ·
   |        ·    ↗   Boundary      ·
   |      ·   ↗       (curved)      ·
   |    ·  ↗──────────────────────────·  <-- Elliptical contours
   |  ·↗                        ·     ·
   |·───────────────────────────────·--> Feature X1
   |·                                ·
   |  ·                             ·
   |    ·                         ·
   |       ·                    ·
   |          ·              ·
   |              ·         ·
   |                  ·   ·
   |                       ·
   +----------------------------------->
   
Decision boundary: Set of x where P(y=0|x) = P(y=1|x)
Result: Quadratic curve (not a straight line like Logistic Regression)
```

**Comparison**:
| Model | Decision Boundary |
|-------|-------------------|
| Logistic Regression | Linear (straight line/hyperplane) |
| Gaussian NB | Quadratic (curved) if σ differ per class; Linear if σ same per class |

---

## 4. Naive Bayes Likelihood Factorization (Conditional Independence)

```
Feature Vector x = [x₁, x₂, x₃, ..., xₙ]

                  P(x|y)
                    |
          [Naive Assumption: Features independent given class]
                    |
         ┌──────────┼──────────┐
         |          |          |
         v          v          v
      P(x₁|y)   P(x₂|y)   P(x₃|y)  ...  P(xₙ|y)
         |          |          |
         +----------+----------+
                    |
                    v
         P(y|x) ∝ P(y) × Π P(x_j|y)
                    |
                    v
              [Ignore P(x) - constant for all y]
```

**Key insight**: The "naive" assumption factors the joint likelihood into simple marginals, making computation tractable.

---

## 5. Multinomial Word Likelihood Diagram (Text Classification)

```
                    SPAM EMAIL DETECTION
                    ===================

Vocabulary (V = 5 words): ["buy", "now", "offer", "meeting", "report"]

               P(word|spam)           P(word|ham)
               ┌────────────┐         ┌────────────┐
          buy  │████████│0.4 │    buy │█│0.1       │
          now  │██████│0.3   │    now │█│0.1       │
        offer  │█████│0.25   │  offer ││0.05       │
      meeting  ││0.02          │meeting│█████│0.25  │
       report  ││0.03          │ report │██████│0.55 │
               └────────────┘         └────────────┘
                 (Laplace smoothed)     (Laplace smoothed)

Email: "buy now offer"
P(spam|"buy now offer") ∝ P(spam) × 0.4 × 0.3 × 0.25
P(ham|"buy now offer")  ∝ P(ham)  × 0.1 × 0.1 × 0.05

→ P(spam|email) > P(ham|email) → Classify as SPAM
```

**Key points**:
- Spam words ("buy", "now", "offer") have higher probabilities in spam class
- Ham words ("meeting", "report") have higher probabilities in ham class
- **Laplace smoothing**: No word gets exactly 0 probability

---

## 6. Laplace Smoothing Effect Visualization

### Without Smoothing (MLE) – Zero Probability Problem
```
Word Counts for "spam" class:
"bitcoin": 0 occurrences
"buy": 50 occurrences
Vocabulary size: V = 1000

P("bitcoin"|spam) = 0/500 = 0  ← PROBLEM!
P(spam|"bitcoin lunch") = 0 × ... = 0  (ignores other evidence)
```

### With Laplace Smoothing (Add-α)
```
P_smoothed("bitcoin"|spam) = (0 + 1) / (500 + 1×1000) = 1/1500 ≈ 0.00067
P_smoothed("buy"|spam)      = (50 + 1) / (500 + 1000) = 51/1500 ≈ 0.034

Effect:
  - "bitcoin" no longer has 0 probability (fixed!)
  - All probabilities slightly redistributed
  - α=1: Laplace smoothing (add 1)
  - α=0.5: Jeffreys smoothing (add 0.5)
  - α→0: Approaches MLE (can have zeros)
  - α→∞: Uniform distribution (all words equally likely)
```

### Visual Comparison
```
Probability of rare word "xyz" given class:

No smoothing:    P("xyz"|c) = 0  ────────────────────● (ZERO!)
Laplace (α=1):   P("xyz"|c) = 1/(N+V)  ──────● (small but >0)
Heavy smooth:     P("xyz"|c) = α/(N+αV)  ──● (more uniform)

● = probability value
──────────────────────────────────────────> α (smoothing parameter)
0                                        ∞
```

---

## 7. ROC Curve for Naive Bayes

```
True Positive Rate (Recall)
  1.0 |                  ●●●●●●●●●●●●
      |               ●●             ●●
      |            ●●                 ●●
      |          ●●                     ●●
  0.8 |        ●●                         ●●
      |       ●                             ●
      |      ●                               ●
      |     ●                                 ●
  0.6 |    ●                                   ●
      |   ●                                     ●
      |  ●                                       ●
      | ●                                         ●
  0.4 |●                                           ●
      |
      |                                               ●
  0.2 |                                                  ●
      |
      |
  0.0 +------------------------------------------------------> False Positive Rate (1 - Specificity)
      0.0                      0.5                         1.0
      
Area Under Curve (AUC) ≈ 0.85

Naive Bayes Note: AUC may be good even though
probability estimates are overconfident (calibration poor).
```

**Threshold movement along ROC**:
- Lower-right (high TPR, high FPR) → Low threshold
- Upper-left (high TPR, low FPR) → Optimal threshold
- Curve shape depends on class separation quality

---

## 8. Calibration Curve – Naive Bayes vs. Logistic Regression

```
Probability
  1.0 |           NB: Overconfident
      |         ●  (below diagonal)
      |       ●
      |     ●
  0.8 |   ●               LR: Well-calibrated
      |  ●                 (near diagonal)
      | ●
      |●          ●──────────●──────────●
  0.6 |            ●        ●
      |              ●    ●
      |                ●
  0.4 |                ●
      |                  ●
      |                    ●
  0.2 |                      ●
      |                        ●
      |                          ●
      |                            ●
  0.0 +------------------------------------------------> 
        0.0   0.2    0.4    0.6    0.8    1.0
                 Mean predicted probability
               
Perfect calibration: Points on diagonal
Naive Bayes: Typically below diagonal (overconfident)
Logistic Regression: Typically near diagonal (well-calibrated)
```

**Why NB overconfident?**:
1. Independence assumption ignored → correlated features double-counted
2. Generative model optimizes joint likelihood, not probability calibration
3. Strong prior (smoothing) biases probabilities

---

## 9. Gaussian Contours – Visualizing Likelihoods

```
2D Feature Space (x₁, x₂) with Gaussian NB:

Class 0 Contours (elliptical, centered at μ₀):
         _..--.._
      .-'        '-.
    .'       ●      '.
   /         μ₀       \
  |    (2.0, 3.0)     |
  |    σ₁=0.5, σ₂=1.0  |
   \                  /
    '.              .'
      '-.        _.-'
          '--..--'

Class 1 Contours (elliptical, centered at μ₁):
         _..--.._
      .-'        '-.
    .'       ●      '.
   /         μ₁       \
  |    (5.0, 6.0)     |
  |    σ₁=1.0, σ₂=0.5  |
   \                  /
    '.              .'
      '-.        _.-'
          '--..--'

Decision boundary lies where contours of different classes intersect,
creating a quadratic curve (since contours are elliptical, not circular,
unless σ₁ = σ₂ for all classes).
```

---

## 10. Bernoulli NB – Binary Feature Representation

```
Document (Email): "buy now offer"
Binary features (word presence: 1=present, 0=absent):

Vocabulary: ["buy", "now", "offer", "meeting", "report"]

Email vector: [1, 1, 1, 0, 0]

P(spam|email) ∝ P(spam) × P(buy=1|spam) × P(now=1|spam) × P(offer=1|spam) 
                     × P(meeting=0|spam) × P(report=0|spam)

Bernoulli NB: Only cares about PRESENCE, not FREQUENCY
  - "buy buy buy" → same as "buy" (both become [1] for "buy")
  - Multinomial NB: Counts frequency (3 vs 1 matters)
```

### Bernoulli vs. Multinomial Visualization
```
Same document: "buy buy now"

Bernoulli NB:
  Vector: [1, 1]  ("buy" present, "now" present)
  Ignores: "buy" appeared twice

Multinomial NB:
  Vector: [2, 1]  ("buy"=2 times, "now"=1 time)
  Uses: Frequency information

When to use which?
  - Bernoulli: Short texts (tweets), presence matters more than count
  - Multinomial: Long texts (emails, docs), frequency informative
```

---

## 11. Independence Assumption Violation – Correlation Effect

```
CORRELATED FEATURES (violates naive assumption):

Feature x₁ and x₂ are correlated (not independent):

           x₂
           ^
           |  ●  ●    ●
           |    ●●  ●● 
           |      ●●●    ← Correlated cluster
           |    ●●  ●●
           |  ●  ●    ●
           +──────────────> x₁

Naive Bayes assumes:
  P(x₁, x₂|y) = P(x₁|y) × P(x₂|y)  ← INCORRECT if correlated

True distribution:
  P(x₁, x₂|y) ≠ P(x₁|y) × P(x₂|y)  ← Dependence ignored

Effect:
  - Evidence "double-counted" (both x₁ and x₂ point same direction)
  - Probability estimates overconfident
  - Ranking (AUC) often still good!
```

**Empirical finding**: Even with independence violation, NB often works well in practice (especially text).

---

## 12. Confusion Matrix Layout (Binary NB)

```
                  ACTUAL
               ┌─────────┬─────────┐
               │  SPAM  │   HAM  │
         ┌─────┼─────────┼─────────┤
  PRED   │SPAM │   TP   │   FP   │ ← Precision = TP/(TP+FP)
         ├─────┼─────────┼─────────┤
 ICTED  │ HAM │   FN   │   TN   │ ← Specificity = TN/(TN+FP)
         └─────┴─────────┴─────────┘
               ↑                   ↑
               Recall = TP/(TP+FN)  (1 - Specificity)

Example for Spam Filter:
  TP = 95  (correctly flagged spam)
  FP = 5   (ham wrongly flagged as spam)
  FN = 10  (spam missed, delivered to inbox)
  TN = 890 (correctly identified ham)

Accuracy = (95+890)/1000 = 98.5%
Precision = 95/(95+5) = 95%
Recall = 95/(95+10) = 90.5%
```

---

## 13. Prior Probability Effect on Decision

```
P(y|x) ∝ P(y) × P(x|y)

Scenario: Very rare disease (prior = 0.01)

Log Posterior:
  log P(y=1|x) = log P(y=1) + log P(x|y=1)
                 = -4.6 + log P(x|y=1)  ← Strong negative prior

  log P(y=0|x) = log P(y=0) + log P(x|y=0)
                 = -0.01 + log P(x|y=0)  ← Weak negative prior

Even if P(x|y=1) > P(x|y=0), the prior can dominate!
This is why rare class detection needs:
  - Strong likelihood evidence (x very indicative of disease)
  - OR: Adjust decision threshold (lower threshold for rare class)
```

---

## 14. Probability Computation with Log Probabilities

```
Problem: Multiplying many small probabilities causes underflow

P(y|x) = P(y) × P(x₁|y) × P(x₂|y) × ... × P(x₁₀₀|y)
        = 0.5 × 0.1 × 0.1 × ... × 0.1
        ≈ 0.5 × (0.1)^100
        = 0.5 × 10^(-100)  ← UNDERFLOW (too small for float)

Solution: Use log probabilities
log P(y|x) = log P(y) + log P(x₁|y) + log P(x₂|y) + ... + log P(x₁₀₀|y)
            = -0.69 + (-2.30) + (-2.30) + ... + (-2.30)
            = -0.69 - 230  = -230.69  ← No underflow!

Comparison:
  Direct:   0.5 × 10^(-100) → 0.0 (underflow)
  Log:      -230.69 → representable

Decision: argmax_y P(y|x) = argmax_y log P(y|x)  (monotonic)
```

---

## 15. Multi-Class Naive Bayes Decision Process

```
Input: Email = "buy now"

Step 1: Compute log P(y) for each class
  log P(spam) = -0.69
  log P(ham) = -0.36
  log P(work) = -1.10

Step 2: Add log likelihoods log P(x_j|y)
  spam:  log P("buy"|spam) + log P("now"|spam) = -0.92 + -1.20 = -2.12
  ham:   log P("buy"|ham) + log P("now"|ham) = -2.30 + -2.30 = -4.60
  work:  log P("buy"|work) + log P("now"|work) = -3.00 + -3.00 = -6.00

Step 3: Sum prior + likelihood
  spam: -0.69 + (-2.12) = -2.81
  ham:  -0.36 + (-4.60) = -4.96
  work: -1.10 + (-6.00) = -7.10

Step 4: argmax → SPAM (highest log probability = -2.81)
```

---

## Key Takeaways for Naive Bayes

1. **Generative model** → Models P(x|y) and P(y), then applies Bayes
2. **Independence assumption** → Makes computation tractable, often violated but works well
3. **Quadratic boundary** (Gaussian NB) → More flexible than linear models
4. **Overconfident probabilities** → Calibrate if probabilities needed
5. **Fast training** → Counts/fits distributions, no iterative optimization
6. **Log probabilities** → Numerical stability for high-dimensional data
7. **Laplace smoothing** → Prevents zero probabilities for unseen features

---

## Connecting Visuals to Metrics

| Diagram | Primary Insight | Metric Highlighted |
|---------|----------------|-------------------|
| Bayes' theorem flow | Generative vs. discriminative | N/A (conceptual) |
| Gaussian likelihoods | Distribution fit quality | Accuracy, Log Loss |
| Quadratic boundary | Non-linear separability | AUC, Decision boundary shape |
| Multinomial word likelihood | Text feature importance | Text classification metrics |
| Laplace smoothing | Zero probability fix | Affects all probability-based metrics |
| ROC curve | Ranking quality | ROC-AUC |
| Calibration curve | Probability reliability | Log Loss, Brier Score |
| Correlation diagram | Independence violation | Overconfidence, poor calibration |
| Log probability | Numerical stability | Enables high-dimensional NB |
