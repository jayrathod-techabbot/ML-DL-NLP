# Support Vector Regression (SVR) - Edge Cases & Pitfalls

## Hyperparameter Sensitivity

SVR is **highly sensitive** to hyperparameter choices. Small changes can drastically alter model behavior.

### C and ε Interaction

```python
# Dangerous: Uninformed defaults
svr = SVR()  # C=1.0, epsilon=0.1, kernel='rbf', gamma='scale'
# These defaults may be terrible for your data scale!

# Better: Scale-aware initialization
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('svr', SVR(C=1.0, epsilon=0.1))  # Still need tuning!
])
```

### Sensitivity Example

```
Dataset: y ranges from 0 to 100

Case 1: epsilon=0.1 (default)
  → Tube width = 0.1% of range → Almost all points are SVs → Slow, overfitted

Case 2: epsilon=1.0 (1% of range)  
  → Reasonable tube → Moderate SVs → Good fit

Case 3: epsilon=10.0 (10% of range)
  → Wide tube → Few SVs → May underfit
  
Same C values interact differently with each ε!
```

### Grid Search Necessity

```python
# MUST do this for any serious SVR usage
param_grid = {
    'svr__C': [0.01, 0.1, 1, 10, 100, 1000],
    'svr__epsilon': [0.001, 0.01, 0.1, 0.5, 1.0],
    'svr__kernel': ['linear', 'rbf'],
    'svr__gamma': ['scale', 'auto', 0.001, 0.01, 0.1]
}

# Without this, you're guessing
```

## Feature Scaling Absolute Necessity

**SVR will fail miserably without proper scaling.** This is not optional.

### What Happens Without Scaling

```python
import numpy as np
from sklearn.svm import SVR

# Unscaled data (bad!)
X_bad = np.array([
    [1, 1000],  # Feature 2 dominates!
    [2, 2000],
    [3, 3000]
])
y = np.array([1, 2, 3])

svr_bad = SVR(kernel='rbf', gamma='scale')
svr_bad.fit(X_bad, y)  # Feature 2 dominates kernel distances!

# Feature 1 is effectively ignored because:
# ||x1 - x2||² ≈ (1000-2000)² = 1,000,000 >> (1-2)² = 1
```

### Proper Scaling

```python
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

pipe = Pipeline([
    ('scaler', StandardScaler()),  # CRITICAL!
    ('svr', SVR(kernel='rbf', C=100, epsilon=0.1))
])

pipe.fit(X, y)  # Now both features contribute equally
```

### Scaling Pitfalls

| Pitfall | Problem | Solution |
|---------|---------|----------|
| Fitting scaler on all data | Data leakage | Fit on train, transform on test |
| Scaling targets inconsistently | C/ε interpretation changes | Scale y if needed, inverse_transform later |
| Using MinMaxScaler with outliers | Outliers compress good data | Use RobustScaler |
| Forgetting to scale new predictions | Wrong predictions | Always use pipeline |

```python
# WRONG - Data leakage!
scaler = StandardScaler()
X_all_scaled = scaler.fit_transform(np.vstack([X_train, X_test]))
X_train_scaled = X_all_scaled[:len(X_train)]
X_test_scaled = X_all_scaled[len(X_train):]

# RIGHT - No leakage
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Note: transform only!
```

## Computational Complexity: O(N²) - O(N³)

SVR is **not feasible for large datasets** due to quadratic/cubic scaling.

### Complexity Breakdown

| Operation | Time Complexity | Memory Complexity | N Limit |
|-----------|----------------|-------------------|---------|
| Training (SMO/NU) | O(N²) to O(N³) | O(N²) | ~10,000 |
| Prediction | O(N_sv * d) | O(N_sv * d) | Depends |
| Kernel matrix | O(N² * d) | O(N²) | ~50,000 |

### Practical Limits

```python
import numpy as np
from sklearn.svm import SVR
import time

# N = 1,000: Fast (~1 second)
# N = 10,000: Slow (~30 seconds)
# N = 100,000: Very slow (~1 hour+)
# N = 1,000,000: Essentially impossible

N = 10000
X = np.random.randn(N, 10)
y = np.random.randn(N)

start = time.time()
svr = SVR(kernel='rbf', C=10, gamma='scale')
svr.fit(X, y)
print(f"Time: {time.time() - start:.2f}s")  # ~30-60s
```

### Workarounds for Large N

```python
# Option 1: Sample down to manageable size
from sklearn.utils import resample
X_sample, y_sample = resample(X, y, n_samples=5000, random_state=42)
svr.fit(X_sample, y_sample)

# Option 2: Use LinearSVR (O(N) complexity)
from sklearn.svm import LinearSVR
linear_svr = LinearSVR(C=1.0, epsilon=0.1)  # Fast, but linear only!

# Option 3: Use SGDRegressor with hinge loss (approximate)
from sklearn.linear_model import SGDRegressor
sgd = SGDRegressor(loss='epsilon_insensitive', epsilon=0.1)

# Option 4: Use different algorithm entirely
from sklearn.ensemble import RandomForestRegressor  # O(N log N)
```

## Kernel Selection Heuristics

Choosing the wrong kernel leads to poor performance.

### Decision Tree for Kernel Selection

```
Start: Is relationship linear?
  │
  ├─ YES → Use LinearSVR (fast) or SVR(kernel='linear')
  │
  └─ NO → Try RBF kernel first (default choice)
           │
           ├─ High-dimensional data (d > 100)?
           │   └─ YES → RBF with gamma='scale' or linear
           │
           ├─ Need interpretability?
           │   └─ YES → Polynomial (degree=2 or 3)
           │
           ├─ Small dataset (N < 1000)?
           │   └─ YES → RBF, fine-tune γ
           │
           └─ Large dataset (N > 10000)?
               └─ NO → RBF still ok, but consider linear or sampling
               └─ YES → LinearSVR or different algorithm
```

### Kernel Performance Guide

| Data Characteristic | Recommended Kernel | Avoid |
|---------------------|-------------------|-------|
| Linear relationship | Linear | Polynomial (overkill) |
| Smooth non-linear | RBF (γ='scale') | Polynomial (unnecessary) |
| Polynomial (known deg) | Polynomial (d=that deg) | RBF (may overfit) |
| High-dim, sparse | Linear | RBF (curse of dimensionality) |
| Small N, low d | RBF or Polynomial | Linear (too restrictive) |
| Noisy data | RBF (γ small) | Polynomial (high d) |

### Common Kernel Mistakes

```python
# MISTAKE 1: Using polynomial with high degree
svr = SVR(kernel='poly', degree=10)  # Numerical instability!
# Fix: degree <= 3 usually

# MISTAKE 2: RBF with default gamma on high-dim data
svr = SVR(kernel='rbf')  # gamma='scale' is better
# Fix: gamma='scale' or manual tuning

# MISTAKE 3: Sigmoid kernel (rarely good for SVR)
svr = SVR(kernel='sigmoid')  # Usually terrible
# Fix: Use RBF or linear
```

## ε Selection Heuristics

Poor ε choice leads to too many/few support vectors.

### Methods for Choosing ε

```python
import numpy as np

# Method 1: Percentile of target std (most common)
epsilon = 0.1 * np.std(y_train)

# Method 2: Based on desired accuracy
desired_accuracy = 5.0  # Accept ±5 units error
epsilon = desired_accuracy

# Method 3: Fraction of target range
epsilon = 0.05 * (y.max() - y.min())  # 5% of range

# Method 4: Based on data noise (if known)
noise_level = 2.0  # Known measurement error
epsilon = noise_level

# Method 5: Percentile of absolute residuals from linear model
from sklearn.linear_model import LinearRegression
lr = LinearRegression()
lr.fit(X_train, y_train)
residuals = np.abs(y_train - lr.predict(X_train))
epsilon = np.percentile(residuals, 30)  # 30th percentile
```

### ε Too Small vs. Too Large

| ε Value | Support Vectors | Model | Problem |
|---------|----------------|-------|---------|
| Too small (0.001) | Almost all points | Overfitted, slow | Ignores the "insensitivity" benefit |
| Too large (10.0) | Very few | Underfitted | Wastes data, poor predictions |
| Just right (0.1) | 10-30% of data | Good fit | Balanced |

### Dynamic ε Based on Data

```python
def suggest_epsilon(y, percentile=0.1):
    """
    Suggest epsilon based on target distribution.
    percentile: fraction of std or IQR to use
    """
    std = np.std(y)
    iqr = np.percentile(y, 75) - np.percentile(y, 25)
    
    # Use robust estimate (IQR) if data is skewed
    if abs(np.mean(y) - np.median(y)) > 0.5 * std:
        return percentile * iqr
    else:
        return percentile * std

epsilon = suggest_epsilon(y_train)
```

## Probability Calibration Issues

SVR does **not** natively support probability estimates (unlike SVC).

### The Problem

```python
from sklearn.svm import SVR

svr = SVR(kernel='rbf', C=100, epsilon=0.1)
svr.fit(X_train, y_train)

# NO probability support!
svr.predict(X_test)  # Returns point predictions only
# svr.predict_proba(X_test)  # DOES NOT EXIST
```

### Workarounds and Their Issues

```python
# Approach 1: Laplace Approximation (complex, approximate)
# Requires custom implementation, assumes Gaussian noise
# Often inaccurate

# Approach 2: Ensemble of SVRs with different epsilons
# Train multiple SVRs, use percentile of predictions
# Computationally expensive

# Approach 3: Switch to probabilistic model
from sklearn.gaussian_process import GaussianProcessRegressor
gpr = GaussianProcessRegressor()
gpr.fit(X_train, y_train)
y_pred, y_std = gpr.predict(X_test, return_std=True)  # Proper uncertainty!

# Approach 4: Quantile regression (see METRICS.md)
# Use separate SVRs for upper/lower quantiles
```

### When You Need Probabilities

| Requirement | Use SVR? | Better Alternative |
|-------------|----------|-------------------|
| Point predictions only | Yes | SVR is fine |
| Prediction intervals | No (hard) | Gaussian Process, Quantile Regression |
| Class probabilities | N/A | SVC with probability=True |
| Uncertainty quantification | No (hard) | Bayesian methods, GP |

## Regression Assumptions (None Strict)

SVR makes **fewer assumptions** than parametric methods, but this has implications.

### Assumptions Comparison

| Method | Assumptions | SVR Compliant? |
|--------|-------------|----------------|
| Linear Regression | Linear relationship, normality, homoscedasticity | No (doesn't assume) |
| OLS | Errors ~ N(0, σ²) | No (robust to violations) |
| Ridge/Lasso | Linear + regularization | No (non-linear via kernel) |
| **SVR** | **None strict** | **Yes** |

### What SVR Doesn't Assume

1. **No linear relationship** — Kernel handles non-linearity
2. **No normality of errors** — ε-insensitive loss is robust
3. **No homoscedasticity** — Different error variances OK
4. **No independence of errors** — Not modeled anyway
5. **No specific distribution** — Non-parametric

### Implications

```python
# SVR works fine with:
# 1. Skewed targets
y = np.expm1(np.random.randn(1000))  # Highly skewed

# 2. Heteroscedastic errors (varying variance)
X = np.linspace(0, 10, 1000)
y = X**2 + np.random.randn(1000) * X  # Variance increases with X

# 3. Outliers
y[0] = y.mean() + 100 * y.std()  # Huge outlier

# 4. Non-linear patterns
y = np.sin(X) + np.cos(2*X)

svr = SVR(kernel='rbf', C=10, epsilon=0.1)
svr.fit(X.reshape(-1, 1), y)  # Works! (with scaling)
```

## Extrapolation Beyond Training Range

SVR **extrapolates poorly** — predictions outside training range are unreliable.

### The Problem

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler

# Training data: x in [0, 10]
X_train = np.linspace(0, 10, 100).reshape(-1, 1)
y_train = np.sin(X_train).ravel() + 0.1 * np.random.randn(100)

# Fit SVR
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train)
svr = SVR(kernel='rbf', C=100, epsilon=0.1)
svr.fit(X_scaled, y_train)

# Test: Extrapolate to [0, 20]
X_test = np.linspace(0, 20, 200).reshape(-1, 1)
X_test_scaled = scaler.transform(X_test)
y_pred = svr.predict(X_test_scaled)

# Result: Beyond x=10, predictions go to mean (flatten out)
# RBF kernel → K(x_new, x_train) ≈ 0 for distant points
# f(x_new) ≈ b (the bias term) for points far from training data
```

### Extrapolation Behavior by Kernel

| Kernel | Extrapolation Behavior | Prediction Outside Range |
|--------|----------------------|-------------------------|
| Linear | Good (continues line) | Continues trend |
| Polynomial | Poor (explodes) | Goes to ±∞ |
| RBF | Very poor | Goes to constant (b) |

### Visualization

```
Training range: [0, 10]
y ^
|      ***     
|    *     *    ← Good fit in training range
|   *       *
|  *         *
|--*---------*--  ← Training data range
|             |
|             |   ← Outside range
|             |   ← RBF: flatlines to constant
|             |   ← Poly: explodes
|_____________|__> x
  0    5    10   15   20
```

### Mitigating Extrapolation Issues

```python
# Option 1: Warn/error on extrapolation
def predict_with_extrapolation_check(svr, scaler, X_train, X_test):
    train_min, train_max = X_train.min(axis=0), X_train.max(axis=0)
    test_min, test_max = X_test.min(axis=0), X_test.max(axis=0)
    
    if (test_min < train_min).any() or (test_max > train_max).any():
        print("WARNING: Extrapolation detected!")
    
    X_test_scaled = scaler.transform(X_test)
    return svr.predict(X_test_scaled)

# Option 2: Use linear kernel for extrapolation-critical tasks
svr_linear = SVR(kernel='linear')  # Better extrapolation

# Option 3: Combine SVR with linear model for edges
# (Complex, rarely worth it)
```

## Handling Outliers (ε Robust but Limited)

SVR is **more robust than OLS** but not immune to outliers.

### Why SVR is Robust

```
OLS: Cost = Σ (y - f(x))²
     → Large error of 10 → penalty = 100
     → Huge influence!

SVR: Cost = Σ max(0, |y - f(x)| - ε)
     → If error < ε → penalty = 0
     → If error = 20, ε = 10 → penalty = 10
     → Less influence than OLS
```

### Limitations

```python
import numpy as np
from sklearn.svm import SVR

# Create data with outliers
X = np.random.randn(100, 1)
y = X.ravel() + 0.1 * np.random.randn(100)

# Add extreme outliers
X_out = np.array([[-10], [10]])
y_out = np.array([100, -100])  # Huge outliers
X_aug = np.vstack([X, X_out])
y_aug = np.concatenate([y, y_out])

# Train SVR
svr = SVR(kernel='rbf', C=1.0, epsilon=0.1)
svr.fit(X_aug, y_aug)  # Outliers still affect if C is large!

# Problem: If C is large, outliers outside tube have strong influence
# Solution: Use smaller C to reduce outlier impact
svr_robust = SVR(kernel='rbf', C=0.1, epsilon=0.5)  # More robust
```

### Outlier Strategies

| Strategy | How | When to Use |
|----------|-----|-------------|
| Small C | Reduces penalty for violations | Moderate outliers |
| Large ε | Puts outliers inside tube | Known noise level |
| Remove outliers | Pre-processing | Extreme outliers |
| RobustScaler | Reduces feature outlier impact | Outliers in features |
| Use quantile SVR | Ignores upper/lower tails | Asymmetric outliers |

```python
# Complete robust SVR pipeline
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVR
from sklearn.ensemble import IsolationForest

# Step 1: Detect outliers
iso = IsolationForest(contamination=0.1, random_state=42)
outlier_mask = iso.fit_predict(X) == 1  # Keep inliers
X_clean = X[outlier_mask]
y_clean = y[outlier_mask]

# Step 2: Robust scaling (less sensitive to outliers)
pipe = Pipeline([
    ('scaler', RobustScaler()),  # Uses median/IQR, not mean/std
    ('svr', SVR(kernel='rbf', C=1.0, epsilon=0.5))  # Moderate C and ε
])

pipe.fit(X_clean, y_clean)
```

## Comparison to Other Regressors

SVR is not always the best choice. Know when to use alternatives.

### Head-to-Head Comparison

#### SVR vs. Linear Regression

| Aspect | SVR | Linear Regression |
|--------|-----|-------------------|
| Non-linear | Yes (with kernel) | No |
| Outliers | Robust (ε-tube) | Sensitive |
| Interpretability | Low (kernel) | High |
| Speed (train) | Slow O(N²) | Fast O(N) |
| Speed (predict) | Medium | Fast |
| Small data | Excellent | Good |
| Large data | Poor | Excellent |

#### SVR vs. Tree-Based (Random Forest, XGBoost)

| Aspect | SVR | Tree-Based |
|--------|-----|------------|
| Non-linear | Yes | Yes |
| Feature scaling | Required | Not needed |
| Interpretability | Low | Medium (feature importance) |
| Extrapolation | Poor | Poor |
| Categorical features | Needs encoding | Native support |
| Speed (train) | Slow | Fast (RF) / Medium (XGB) |
| Hyperparameter tuning | Tricky (C, ε, kernel) | Easier |
| Small data | Good | May overfit |
| Large data | Poor | Excellent |

#### SVR vs. Neural Networks

| Aspect | SVR | Neural Networks |
|--------|-----|-----------------|
| Data size | Small-medium | Any |
| Training speed | Slow (medium data) | Slow (large data) |
| Prediction speed | Medium | Fast (after training) |
| Hyperparameters | Few (C, ε, kernel) | Many (architecture, etc.) |
| Feature scaling | Required | Required |
| Probabilistic output | No (hard) | Yes (with modifications) |
| Global vs. local | Global function | Can be either |

### When to Choose SVR

```
Choose SVR when:
✓ Small to medium dataset (N < 10,000)
✓ Need robustness to outliers
✓ Non-linear relationship (use RBF kernel)
✓ Sparse solution desired (few support vectors)
✓ Well-understood kernel methods
✓ High-dimensional feature space with kernel trick

Avoid SVR when:
✗ Large dataset (N > 10,000) → Use RF/XGBoost/LinearSVR
✗ Need interpretability → Use linear models or trees
✗ Need probability estimates → Use GP or Bayesian methods
✗ Extrapolation critical → Use linear models
✗ Categorical features dominant → Use tree-based
✗ Real-time training → Use simpler models
```

### Model Selection Decision Tree

```
Start: How much data?
│
├─ N > 50,000
│   └─ Use: Linear models, RF, XGBoost, Neural nets
│       Avoid: SVR (too slow)
│
├─ 10,000 < N < 50,000
│   ├─ Need kernel? → LinearSVR or sample data
│   └─ No kernel? → LinearSVR
│
└─ N < 10,000
    │
    ├─ Linear relationship?
    │   └─ Yes → Linear regression (interpretable)
    │
    ├─ Need interpretability?
    │   └─ Yes → Linear models, explainable trees
    │
    ├─ Outliers present?
    │   ├─ Yes → SVR (with tuning) or Robust methods
    │   └─ No → Any method works
    │
    └─ Small data (N < 1,000)?
        └─ Yes → SVR with RBF is excellent choice!
```

## Summary of Edge Cases

| Edge Case | Problem | Solution |
|-----------|---------|----------|
| No scaling | Terrible performance | Always use StandardScaler/RobustScaler |
| Large N | O(N³) complexity | Sample, LinearSVR, or different algorithm |
| Wrong kernel | Poor fit | Start with RBF, validate with linear |
| Bad C/ε | Over/underfitting | Grid search with cross-validation |
| Extrapolation | Unreliable predictions | Avoid or use linear kernel |
| Outliers | Still influential | Reduce C, increase ε, or remove |
| Need probabilities | Not supported | Use GP, quantile regression, or ensemble |
| Categorical features | Poor kernel performance | Encode properly or use tree-based |
| High dimensionality | Curse of dimensionality | Use linear kernel or dimensionality reduction |
