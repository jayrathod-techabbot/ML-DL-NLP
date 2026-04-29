# Support Vector Machine (SVM) – Edge Cases & Pitfalls

## Overview
SVMs are powerful but sensitive to data characteristics and hyperparameter choices. Understanding edge cases is critical for robust deployment. This document covers failure modes, sensitivity analysis, and mitigation strategies.

---

## 1. Sensitivity to Feature Scaling

### 1.1 The Scale Problem

SVMs use distance-based optimization (margin maximization). Features on different scales distort the geometry:

```python
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Simulated data with different scales
np.random.seed(42)
X_raw = np.random.randn(200, 2)
X_raw[:, 0] = X_raw[:, 0] * 100      # Feature 1: scale ~100
X_raw[:, 1] = X_raw[:, 1] * 0.01     # Feature 2: scale ~0.01

y = (X_raw[:, 0] + X_raw[:, 1] > 0).astype(int) * 2 - 1  # Binary labels

# Split
X_train, X_test = X_raw[:150], X_raw[150:]
y_train, y_test = y[:150], y[150:]

# Without scaling
svm_raw = SVC(kernel='rbf', C=1.0, gamma='scale')
svm_raw.fit(X_train, y_train)
y_pred_raw = svm_raw.predict(X_test)
acc_raw = accuracy_score(y_test, y_pred_raw)

print(f"Without scaling: Accuracy = {acc_raw:.4f}")
print(f"Support vectors: {len(svm_raw.support_)} / {len(X_train)}")

# With standardization
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

svm_scaled = SVC(kernel='rbf', C=1.0, gamma='scale')
svm_scaled.fit(X_train_scaled, y_train)
y_pred_scaled = svm_scaled.predict(X_test_scaled)
acc_scaled = accuracy_score(y_test, y_pred_scaled)

print(f"With scaling:    Accuracy = {acc_scaled:.4f}")
print(f"Support vectors: {len(svm_scaled.support_)} / {len(X_train)}")
```

**Geometric Distortion:**
```
Without Scaling:

        Feature 1 (scale: 100)
        │
        ▼
  ●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●
  ●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●  Feature 2 (scale: 0.01)
                                              │
                                              ▼
    ○○○○○○○○○○○○○○○○○○○○○○○○○○○○○○○○
    ○○○○○○○○○○○○○○○○○○○○○○○○○○○○○○○○

The decision boundary is nearly vertical because
Feature 1 dominates the distance metric.
```

```
With Scaling:

        Feature 1 (std: 1.0)
        │
        ▼
  ●●●  --------------------------  ●●●
  ●●●                             ●●●
      
      
      
    ○○○                             ○○○
    ○○○  --------------------------  ○○○
              Feature 2 (std: 1.0)

Both features contribute equally to the
margin computation → balanced decision boundary.
```

### 1.2 When Scaling Matters Most

| Scenario | Impact | Mitigation |
|----------|--------|------------|
| **RBF Kernel** | Critical: distance-based | Always scale | 
| **Polynomial Kernel** | High: feature products | Standardize or normalize |
| **Linear Kernel** | Moderate: dot product | Standardization helps |
| **Sigmoid Kernel** | High | Scale to [-1, 1] |
| **Sparse data** | Low (already normalized) | Check L2 normalization |

**Best Practice: Pipeline Integration**

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

svm_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC(kernel='rbf', C=1.0, gamma='scale', probability=True))
])

svm_pipeline.fit(X_train, y_train)
y_pred = svm_pipeline.predict(X_test)
```

---

## 2. Kernel Choice Impact

### 2.1 Kernel Performance Sensitivity

**Linear Kernel Pitfalls:**
- ❌ Non-linear decision boundaries → poor accuracy
- ❌ Interactions between features ignored
- ✅ Fast training: O(n_samples × n_features)
- ✅ Interpretable: coefficients show feature importance
- ✅ Low risk of overfitting

**Case Study: XOR Problem**
```python
# XOR: Linear kernel fails completely
X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_xor = np.array([0, 1, 1, 0])  # Non-linear!

svm_linear = SVC(kernel='linear', C=1.0)
svm_linear.fit(X_xor, y_xor)
print(f"Linear accuracy: {svm_linear.score(X_xor, y_xor):.1%}")
# Output: 50.0% (random guessing)

svm_rbf = SVC(kernel='rbf', C=1.0, gamma=1.0)
svm_rbf.fit(X_xor, y_xor)
print(f"RBF accuracy: {svm_rbf.score(X_xor, y_xor):.1%}")
# Output: 100.0%
```

**Polynomial Kernel Pitfalls:**
- ❌ High degree → numerical instability
- ❌ Large feature space → memory overflow
- ❌ Overfitting on noisy data
- ✅ Captures feature interactions

```python
# Numerical instability example
X_poly = np.random.randn(1000, 50)
for degree in [2, 3, 4, 5]:
    try:
        svm_poly = SVC(kernel='poly', degree=degree, C=1.0)
        svm_poly.fit(X_poly, np.random.randint(0, 2, 1000))
        print(f"Degree {degree}: Success")
    except Exception as e:
        print(f"Degree {degree}: Failed - {e}")
```

**RBF Kernel Pitfalls:**
- ❌ Gamma too high → overfitting (memorization)
- ❌ Gamma too low → underfitting (oversmoothing)
- ❌ No native feature importance
- ✅ Universal approximator (any decision boundary)
- ✅ Robust to moderate noise

**Gamma Sensitivity Analysis:**
```python
from sklearn.model_selection import validation_curve

param_range = np.logspace(-3, 2, 6)  # [0.001, 0.01, 0.1, 1, 10, 100]

train_scores, val_scores = validation_curve(
    SVC(C=1.0),
    X_train, y_train,
    param_name='gamma',
    param_range=param_range,
    cv=5,
    scoring='accuracy'
)

plt.figure(figsize=(10, 6))
plt.semilogx(param_range, np.mean(train_scores, axis=1), 'o-', label='Training')
plt.semilogx(param_range, np.mean(val_scores, axis=1), 'o-', label='Validation')
plt.xlabel('Gamma (log scale)')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Gamma Sensitivity - RBF Kernel')
plt.show()
```

**Interpretation:**
- Gamma = 0.001: Underfitting (both curves low)
- Gamma = 0.01: Optimal (validation peak)
- Gamma = 100: Overfitting (training 100%, validation drops)

---

## 3. Probability Calibration Required

### 3.1 The Calibration Gap

Decision function values ≠ probabilities. Direct use causes systematic errors:

```python
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve

# Train SVM
svm = SVC(kernel='rbf', C=1.0, probability=False)
svm.fit(X_train, y_train)

# Decision scores (NOT probabilities)
scores = svm.decision_function(X_test)

# Scale scores to [0, 1] (WRONG!)
scores_scaled = (scores - scores.min()) / (scores.max() - scores.min())

# Check calibration
prob_true_raw, prob_pred_raw = calibration_curve(y_test, scores_scaled, n_bins=10)

plt.figure(figsize=(10, 6))
plt.plot([0, 1], [0, 1], 'k:', label='Perfectly calibrated')
plt.plot(prob_pred_raw, prob_true_raw, 's-', label='Uncalibrated SVM')
plt.xlabel('Mean predicted probability')
plt.ylabel('Fraction of positives')
plt.title('Calibration Curve - Uncalibrated SVM')
plt.legend()
plt.show()
```

**Typical Miscalibration Patterns:**

```
Bins    Predicted   Actual    Error    Issue
------------------------------------------------
[0.0-0.1]   0.05      0.15     +0.10   Too pessimistic
[0.1-0.2]   0.15      0.20     +0.05   Too pessimistic
[0.2-0.3]   0.25      0.35     +0.10   Too pessimistic
[0.3-0.4]   0.35      0.50     +0.15   Too pessimistic
[0.4-0.5]   0.45      0.65     +0.20   Severe underconfidence
[0.5-0.6]   0.55      0.70     +0.15   Underconfidence
[0.6-0.7]   0.65      0.75     +0.10   Underconfidence
[0.7-0.8]   0.75      0.80     +0.05   Slight underconfidence
[0.8-0.9]   0.85      0.85     0.00    Okay
[0.9-1.0]   0.95      0.90     -0.05   Overconfident

Pattern: Sigmoid-shaped miscalibration
```

### 3.2 Real-World Consequences

**Medical Diagnosis (Cancer Detection):**
```python
# Uncalibrated SVM prediction
raw_score = 2.5  # Positive decision

# Naive probability interpretation
prob_naive = 1.0 if raw_score > 0 else 0.0
print(f"Naive prediction: {prob_naive:.0%} cancer risk")
# Output: 100% cancer risk (WRONG!)

# Actual probability via Platt scaling
# P(cancer|score=2.5) might be only 75%
print(f"Calibrated prediction: 75% cancer risk")
# Doctor treats differently based on 75% vs 100%
```

**Finance (Credit Risk):**
```python
# Loan approval threshold = 20% default probability
raw_scores = np.array([1.2, -0.5, 2.8, 0.3])  # 4 applicants

# Uncalibrated decisions
predictions_uncalibrated = (raw_scores > 0).astype(int)
print(f"Reject (0) / Approve (1): {predictions_uncalibrated}")
# Output: [1, 0, 1, 1] → All positive scores approved

# Calibrated probabilities
calibrated_probs = np.array([0.35, 0.05, 0.82, 0.28])
predictions_calibrated = (calibrated_probs < 0.20).astype(int)
print(f"Reject/Credit: {predictions_calibrated}")
# Output: [0, 1, 0, 0] → Only applicant 2 approved
# Different business decisions!
```

### 3.3 Calibration Quality Assessment

```python
from sklearn.metrics import brier_score_loss, log_loss

# Brier Score (lower = better calibrated)
brier_svm_raw = brier_score_loss(y_test, scores_scaled)
brier_svm_calibrated = brier_score_loss(y_test, calibrated_probs)

print(f"Brier Score (uncalibrated): {brier_svm_raw:.4f}")
print(f"Brier Score (calibrated):   {brier_svm_calibrated:.4f}")
print(f"Improvement: {(brier_svm_raw - brier_svm_calibrated)/brier_svm_raw:.1%}")

# Log Loss (sensitive to overconfidence)
logloss_svm_raw = log_loss(y_test, scores_scaled)
logloss_svm_calibrated = log_loss(y_test, calibrated_probs)

print(f"Log Loss (uncalibrated): {logloss_svm_raw:.4f}")
print(f"Log Loss (calibrated):   {logloss_svm_calibrated:.4f}")
```

**Acceptable Calibration Thresholds:**
- Brier Score < 0.15: Excellent
- Brier Score 0.15–0.25: Good
- Brier Score > 0.25: Poor
- ECE < 0.05: Well calibrated
- ECE 0.05–0.10: Acceptable
- ECE > 0.10: Poor

---

## 4. Imbalanced Data Handling

### 4.1 The Imbalance Problem

Standard SVM maximizes overall margin, ignoring class distribution:

```
Severe Imbalance (95% Class 0, 5% Class 1):

    Class 0 (●): 950 samples
    Class 1 (○): 50 samples

    ●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●
    ●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●
    ●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●
    ●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●
    ●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●
    ──────────────────────────────────────────── Decision boundary
                         ○
                       ○   ○
                     ○       ○
                   ○           ○
                 ○               ○
               ○                   ○
             ○                       ○
           ○                           ○
         ○                               ○
       ○                                   ○

Decision boundary pushed toward minority class
→ High accuracy on majority, zero recall on minority
```

### 4.2 Metrics Distortion

```python
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Imbalanced test set
y_test_imbalanced = np.array([0]*95 + [1]*5)  # 95% vs 5%

# Naive classifier (always predict 0)
y_pred_naive = np.zeros(100)

acc = accuracy_score(y_test_imbalanced, y_pred_naive)
prec = precision_score(y_test_imbalanced, y_pred_naive, zero_division=0)
rec = recall_score(y_test_imbalanced, y_pred_naive)
f1 = f1_score(y_test_imbalanced, y_pred_naive, zero_division=0)

print(f"Accuracy: {acc:.1%}  (misleading!")
print(f"Precision: {prec:.1%}")
print(f"Recall:    {rec:.1%}  (misses all minority)")
print(f"F1-Score:  {f1:.1%}")
```

Output:
```
Accuracy: 95.0%  ← Looks great!
Recall:    0.0%    ← Actually useless
```

### 4.3 class_weight='balanced' Mechanics

Weight formula: \(w_i = \frac{n}{k \cdot n_i}\)

- \(n\) = total samples
- \(n_i\) = samples in class \(i\)
- \(k\) = number of classes

**Example Calculation:**
- Class 0: 950 samples
- Class 1: 50 samples
- Total: 1000 samples, \(k=2\)

\[w_0 = \frac{1000}{2 \times 950} = 0.526\]
\[w_1 = \frac{1000}{2 \times 50} = 10.0\]

Class 1 gets ~19× higher penalty for misclassification!

```python
from sklearn.svm import SVC

# Without balancing
svm_raw = SVC(kernel='rbf', C=1.0, class_weight=None)
svm_raw.fit(X_train_imbalanced, y_train_imbalanced)
y_pred_raw = svm_raw.predict(X_test)

# With balancing
svm_balanced = SVC(kernel='rbf', C=1.0, class_weight='balanced')
svm_balanced.fit(X_train_imbalanced, y_train_imbalanced)
y_pred_balanced = svm_balanced.predict(X_test)

print("Performance Comparison:")
print(f"Raw SVM -    Recall: {recall_score(y_test, y_pred_raw):.3f}")
print(f"Balanced SVM - Recall: {recall_score(y_test, y_pred_balanced):.3f}")
```

### 4.4 Custom Weight Tuning

```python
from sklearn.model_selection import GridSearchCV

# Define weight ratios to test
weight_ratios = [1, 5, 10, 20, 50, 100]

results = []
for ratio in weight_ratios:
    weights = {0: 1.0, 1: ratio}
    
    svm = SVC(kernel='rbf', C=1.0, class_weight=weights)
    
    # Cross-validated recall
    recall = cross_val_score(svm, X_train, y_train, cv=5, 
                              scoring='recall').mean()
    precision = cross_val_score(svm, X_train, y_train, cv=5,
                                scoring='precision').mean()
    
    results.append({
        'ratio': ratio,
        'recall': recall,
        'precision': precision,
        'f1': 2 * recall * precision / (recall + precision) if (recall + precision) > 0 else 0
    })

# Find optimal ratio
results_df = pd.DataFrame(results)
optimal = results_df.loc[results_df['f1'].idxmax()]

print(f"Optimal weight ratio: {optimal['ratio']}")
print(f"F1-Score: {optimal['f1']:.3f}")
print(f"Recall: {optimal['recall']:.3f}, Precision: {optimal['precision']:.3f}")
```

**Trade-off Curve:**

```
Weight Ratio vs Performance:

Ratio  Recall  Precision  F1
1      0.30    0.85       0.45
5      0.55    0.75       0.63
10     0.70    0.68       0.69  ← Optimal
20     0.78    0.55       0.64
50     0.85    0.35       0.49
100    0.90    0.20       0.33
```

As ratio increases: Recall ↑, Precision ↓

---

## 5. High-Dimensional vs Low-Dimensional Regimes

### 5.1 The Curse of Dimensionality

**Low-Dimensional (p << n):**
- Examples: p=10 features, n=10,000 samples
- Plenty of data per dimension
- Linear kernel often sufficient
- Regularization less critical
- Risk: Underfitting with overly simple model

**High-Dimensional (p ≈ n or p > n):**
- Examples: p=10,000 features, n=100 samples
- Common in genomics, text mining
- Kernel trick extremely valuable
- Strong regularization needed
- Risk: Overfitting, numerical instability

### 5.2 p >> n Scenario

```python
p, n = 5000, 100  # High-dimensional
X_high = np.random.randn(n, p)
y_high = (X_high[:, 0] + X_high[:, 1] > 0).astype(int) * 2 - 1

# Without regularization
svm_unreg = SVC(kernel='linear', C=1e10)  # Very high C
try:
    svm_unreg.fit(X_high, y_high)
    print("Unregularized: Success (but overfitting!)")
except Exception as e:
    print(f"Unregularized: Failed - {e}")

# With strong regularization
svm_reg = SVC(kernel='linear', C=0.01)  # Very low C
svm_reg.fit(X_high, y_high)
print(f"Regularized: Success, SV ratio = {len(svm_reg.support_)/n:.1%}")
```

**Why strong regularization?**

With \(p >> n\), there exist infinitely many hyperplanes perfectly separating the data. Without regularization:
- \(\|w\|\) becomes very large
- Margin \(2/\|w\|\) becomes very small
- Model memorizes noise
- Generalization to new data fails

### 5.3 The \(\|w\|\) Growth Problem

```
p >> n case: Finding separating hyperplane

Objective: min ½||w||² + C∑ξ_i
Subject to: y_i(w^T x_i + b) ≥ 1 - ξ_i

With many dimensions:
- Can always increase ||w|| to satisfy constraints
- ξ_i can be driven to 0
- Solution: unbounded (||w|| → ∞) if C finite

Therefore: MUST use small C (strong regularization)
            to penalize large ||w||
```

### 5.4 Feature Selection for High-Dimensional Data

```python
from sklearn.feature_selection import SelectKBest, f_classif

# Step 1: Select top-k features
selector = SelectKBest(score_func=f_classif, k=100)
X_selected = selector.fit_transform(X_high, y_high)

# Step 2: Train SVM on reduced space
svm_reduced = SVC(kernel='rbf', C=1.0)
svm_reduced.fit(X_selected, y_high)

print(f"Original dimensions: {p}")
print(f"Reduced dimensions: {X_selected.shape[1]}")
print(f"Support vector ratio: {len(svm_reduced.support_)/n:.1%}")
```

**Alternative: L1-Regularized SVM**

```python
from sklearn.svm import LinearSVC

# L1 penalty induces sparsity (feature selection)
svm_l1 = LinearSVC(penalty='l1', dual=False, C=0.1)
svm_l1.fit(X_high, y_high)

# Count non-zero coefficients
non_zero = np.sum(np.abs(svm_l1.coef_) > 1e-10)
print(f"Non-zero features: {non_zero} / {p}")
print(f"Feature reduction: {100*non_zero/p:.1f}%")
```

---

## 6. C Parameter Trade-off

### 6.1 The C Parameter

\(C\) controls the trade-off between:
1. **Margin width** (\(1/\|w\|\)) — maximized when \(C\) small
2. **Classification errors** (slack variables \(\xi_i\)) — minimized when \(C\) large

Optimization problem:
\[\min_{w,b,\xi} \frac{1}{2}\|w\|^2 + C \sum_{i=1}^n \xi_i\]

Subject to:
\[y_i(w^T x_i + b) \geq 1 - \xi_i, \quad \xi_i \geq 0\]

### 6.2 C → 0 (Large Margin, Many Violations)

```
C = 0.001 → Prioritize margin width

      ●           ●                       ●
        ●                               ●
          ●           ─────────────────────────
                       Decision boundary (nearly 50/50)
                                          
            ●                           ●
                                          
                                          
              ●                         ●
                                         
                                          
                                          
                                           ○
                                          
                                          
                                          
                                          
                                          
                                           ○
                                          
                                          
                                         
                                          
                                           ○

Characteristics:
- Very wide margin (||w|| very small)
- Many support vectors
- Many misclassifications allowed
- Underfitting: boundary too simple
```

**Mathematical Effect:**
\[C \to 0 \implies \text{Margin} \to \max, \quad \sum \xi_i \to \text{large}\]

```python
C_values = [0.001, 0.01, 0.1]
for C in C_values:
    svm = SVC(kernel='rbf', C=C)
    svm.fit(X_train, y_train)
    
    n_sv = len(svm.support_)
    train_acc = svm.score(X_train, y_train)
    test_acc = svm.score(X_test, y_test)
    
    print(f"C={C:<6} SV={n_sv:>4}  Train={train_acc:.3f}  Test={test_acc:.3f}")
```

Output:
```
C=0.001  SV=  30  Train=0.720  Test=0.690   ← Underfitting
C=0.01   SV=  95  Train=0.880  Test=0.850
C=0.1    SV= 210  Train=0.940  Test=0.910
```

---

## 7. Nonlinear Kernels vs. Linear

### 7.1 When Nonlinear is Essential

**Use nonlinear kernels when:**
- ✓ Decision boundary is curved or complex
- ✓ Features interact multiplicatively
- ✓ Data forms clusters/islands
- ✓ XOR-like patterns exist
- ✓ Feature space < 10,000 (computational feasible)

**Use linear kernel when:**
- ✓ Data is linearly separable or nearly so
- ✓ High-dimensional sparse data (text, genomics)
- ✓ Interpretability > accuracy
- ✓ Large datasets (n > 100,000)
- ✓ Need fast training/prediction

### 7.2 Performance Comparison

```python
from sklearn.datasets import make_moons, make_circles

# Non-linear dataset
X_moons, y_moons = make_moons(n_samples=500, noise=0.15)

# Compare kernels
kernels = ['linear', 'poly', 'rbf', 'sigmoid']
results = {}

for kernel in kernels:
    if kernel == 'poly':
        svm = SVC(kernel=kernel, degree=3, C=1.0)
    elif kernel == 'sigmoid':
        svm = SVC(kernel=kernel, C=1.0)
    else:
        svm = SVC(kernel=kernel, C=1.0)
    
    svm.fit(X_moons, y_moons)
    acc = svm.score(X_moons, y_moons)
    
    results[kernel] = {
        'accuracy': acc,
        'n_support_vectors': len(svm.support_)
    }

print("Moons Dataset Results:")
for kernel, res in results.items():
    print(f"{kernel:<10} Accuracy: {res['accuracy']:.3f}  SVs: {res['n_support_vectors']}")
```

**Expected Output:**
```
linear     Accuracy: 0.864  SVs: 185  ← Fails on curved boundary
poly       Accuracy: 0.978  SVs: 127  ← Good with degree 3
rbf        Accuracy: 0.992  SVs:  89  ← Best performance
sigmoid    Accuracy: 0.896  SVs: 201  ← Suboptimal
```

### 7.3 Kernel Selection Decision Tree

```
                    Start
                      │
                      ▼
              Is p >> n? (e.g., p > 1000, n < 1000)
                      │
          ┌───────────┴───────────┐
          │                       │
         Yes                     No
          │                       │
          ▼                       ▼
   Use Linear               Is decision boundary
   with strong             obviously non-linear?
   regularization          (visualize, domain knowledge)
          │                       │
          │          ┌────────────┴────────────┐
          │          │                         │
          ▼          ▼                         ▼
   Likely overkill    Yes                     No
   if nonlinear       │                       │
          │           ▼                       ▼
          │    Try RBF kernel          Try Linear first
          │    (gamma='scale')         (kernel='linear')
          │           │                       │
          │           ▼                       ▼
          │    Performance OK?           Performance OK?
          │           │                       │
          │          No                      No
          │           │                       │
          │           ▼                       ▼
          │    Try Poly (degree=3)    Try RBF kernel
          │           │                     (flexible)
          │           ▼                       │
          │    Performance OK?               │
          │           │                       │
          │          No                      ▼
          │           │                Ensemble or
          │           ▼                feature engineer
          │    Consider ensemble
          │    (SVM + other models)
          │
          ▼
   Fall back to
   Random Forest
   or XGBoost
   for very high-dim
```

---

## 8. Computational Complexity

### 8.1 Theoretical Complexity

| Operation | Complexity | Notes |
|-----------|-----------|-------|
| Training | \(O(n^2)\) to \(O(n^3)\) | \(n\) = training samples |
| Memory | \(O(n^2)\) | Kernel matrix size |
| Prediction | \(O(d \times n_{SV})\) | \(d\) = features, \(n_{SV}\) = support vectors |
| Cross-validation | \(O(k \times n^3)\) | \(k\) = CV folds |

### 8.2 Practical Scaling

```python
import time
import matplotlib.pyplot as plt
from sklearn.svm import SVC

sample_sizes = [100, 500, 1000, 2000, 5000]
training_times = []

for n_samples in sample_sizes:
    # Generate data
    X = np.random.randn(n_samples, 20)
    y = np.random.randint(0, 2, n_samples)
    
    # Train SVM
    start = time.time()
    svm = SVC(kernel='rbf', C=1.0)
    svm.fit(X, y)
    elapsed = time.time() - start
    
    training_times.append(elapsed)
    print(f"n={n_samples:5d}: {elapsed:.3f} seconds")

# Plot scaling
plt.figure(figsize=(10, 6))
plt.plot(sample_sizes, training_times, 'o-', label='RBF kernel')
plt.plot(sample_sizes, 
         [t * (n/500)**2 for n, t in zip(sample_sizes, training_times[:1])], 
         '--', label='O(n²) reference')
plt.plot(sample_sizes,
         [t * (n/500)**3 for n, t in zip(sample_sizes, training_times[:1])],
         ':', label='O(n³) reference')
plt.xlabel('Number of training samples')
plt.ylabel('Training time (seconds)')
plt.yscale('log')
plt.xscale('log')
plt.legend()
plt.title('SVM Training Time Scaling')
plt.grid(True)
plt.show()
```

**Typical Results:**
```
n=  100: 0.005 seconds
n=  500: 0.080 seconds    (~16×, close to n²)
n= 1000: 0.400 seconds    (~5×, between n² and n³)
n= 2000: 2.500 seconds    (~6×)
n= 5000: 45.000 seconds   (~18×, worse than n³ for large n)
```

### 8.3 Why O(n²) to O(n³)?

**Quadratic Programming:**
The dual SVM problem is a QP:
\[\max_{\alpha} \sum_{i=1}^n \alpha_i - \frac{1}{2} \sum_{i=1}^n \sum_{j=1}^n \alpha_i \alpha_j y_i y_j K(\mathbf{x}_i, \mathbf{x}_j)\]

**Constraints:**
\[0 \leq \alpha_i \leq C, \quad \sum_{i=1}^n \alpha_i y_i = 0\]

**Key Factors:**
1. **Kernel matrix K**: \(n \times n\) → \(O(n^2)\) memory
2. **QP optimization**: Interior point methods → \(O(n^3)\) time
3. **Decomposition methods** (SMO): \(O(n^2)\) per iteration, fewer iterations

### 8.4 Mitigation Strategies

**1. Subset Selection (Approximation)**

```python
from sklearn.svm import LinearSVC

# For very large datasets, use LinearSVC (liblinear)
# Or use SGDClassifier with hinge loss
from sklearn.linear_model import SGDClassifier

sgd_svm = SGDClassifier(loss='hinge', alpha=1/(n_samples*C), 
                        max_iter=1000, tol=1e-3)

start = time.time()
sgd_svm.fit(X_large, y_large)
elapsed = time.time() - start

print(f"SGD SVM training time: {elapsed:.2f}s")
print(f"Linear SVM would take ~{elapsed * (n_large/5000)**2:.0f}s")
```

**2. Approximate Kernel Methods**

```python
from sklearn.kernel_approximation import RBFSampler

# Nystroem approximation
from sklearn.kernel_approximation import Nystroem

# Approximate RBF kernel
rbf_feature = RBFSampler(gamma=1.0, n_components=1000)
X_transformed = rbf_feature.fit_transform(X_large)

# Now use linear SVM on transformed features
svm_linear = LinearSVC(dual=False, C=1.0)

start = time.time()
svm_linear.fit(X_transformed, y_large)
elapsed = time.time() - start

print(f"Approximate kernel SVM: {elapsed:.2f}s")
```

**3. Working Set Selection**

```python
# Use shrinking heuristic (default in sklearn SVC)
svm = SVC(kernel='rbf', C=1.0, shrinking=True)  # Default

# Shrinking removes samples unlikely to be SVs
# during optimization
```

**4. Parallelization Limits**

```python
# SVM training is hard to parallelize
# Use multiple C values in parallel instead
from joblib import Parallel, delayed

def train_svm_c(C_value):
    svm = SVC(kernel='rbf', C=C_value)
    svm.fit(X_train, y_train)
    return svm.score(X_val, y_val)

# Evaluate multiple C in parallel
C_values = [0.01, 0.1, 1.0, 10.0, 100.0]
results = Parallel(n_jobs=-1)(delayed(train_svm_c)(C) for C in C_values)
```

---

## 9. Memory Consumption Edge Cases

### 9.1 Kernel Matrix Memory

For \(n\) samples, kernel matrix is \(n \times n\):

```python
import sys

def kernel_matrix_memory(n_samples):
    # Double precision = 8 bytes
    bytes_needed = n_samples**2 * 8
    mb = bytes_needed / (1024**2)
    gb = bytes_needed / (1024**3)
    return mb, gb

for n in [1000, 5000, 10000, 50000]:
    mb, gb = kernel_matrix_memory(n)
    print(f"n={n:6d}: {mb:8.1f} MB ({gb:6.2f} GB)")
```

Output:
```
n=  1000:      7.6 MB (  0.01 GB)  ← OK
n=  5000:    190.7 MB (  0.19 GB)  ← OK
n= 10000:    762.9 MB (  0.73 GB)  ← Caution
n= 50000:   19073.5 MB ( 17.8 GB)  ← Out of memory!
```

### 9.2 Kernel Cache Size

```python
# Control kernel cache in sklearn
svm = SVC(kernel='rbf', C=1.0, cache_size=500)  # MB

# For large datasets, increase cache
svm_large = SVC(kernel='rbf', C=1.0, cache_size=2000)  # 2 GB
```

**Rule of Thumb:**
- n < 5,000: Default cache (200 MB) OK
- 5,000 < n < 20,000: Increase to 1-2 GB
- n > 20,000: Use approximation methods

---

## 10. Summary of Edge Cases

| Edge Case | Symptom | Detection | Solution |
|-----------|---------|-----------|----------|
| **Unscaled features** | Poor performance, biased boundary | Check feature ranges | StandardScaler/MinMaxScaler |
| **Wrong kernel** | Low accuracy, overfitting | Validation curve, learning curve | Try linear, poly, RBF systematically |
| **Uncalibrated probabilities** | Wrong risk assessments | Calibration curve, Brier score | Platt scaling, isotonic regression |
| **Class imbalance** | Zero recall on minority | Confusion matrix, recall | class_weight='balanced' or custom |
| **High dimensionality** | Overfitting, numerical issues | n_support_vectors/n_samples | Strong regularization, feature selection |
| **C too small** | Underfitting, wide margin | Learning curve, support vector ratio | Increase C gradually |
| **C too large** | Overfitting, narrow margin | Gap between train/test scores | Decrease C, more regularization |
| **Large dataset** | Memory error, slow training | n_samples > 10,000 | LinearSVC, SGD, approximate kernels |
| **Wrong gamma (RBF)** | Over/underfitting | Validation curve over gamma | Grid search, gamma='scale' |
| **Multicollinearity** | Unstable coefficients | Large coef_ variance | Regularization, PCA |