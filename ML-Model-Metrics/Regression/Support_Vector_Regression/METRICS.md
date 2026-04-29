# Support Vector Regression (SVR) - Metrics & Parameters

## Core Concept

Support Vector Regression (SVR) applies the SVM principle to regression problems by using an ε-insensitive loss function that ignores errors within a certain margin.

## ε-Insensitive Loss (Tube)

The ε-insensitive loss function is the foundation of SVR:

```
Lε(y, f(x)) = max(0, |y - f(x)| - ε)
```

- Errors **within ±ε** of the predicted value incur **zero penalty**
- Only errors **outside the tube** contribute to the loss
- Creates a "tube" of width 2ε around the regression function

### Mathematical Formulation

```
minimize: (1/2)||w||² + C * Σ (ξ_i + ξ_i*)
subject to:
    y_i - <w,x_i> - b ≤ ε + ξ_i
    <w,x_i> + b - y_i ≤ ε + ξ_i*
    ξ_i, ξ_i* ≥ 0
```

Where:
- `w`: weight vector
- `b`: bias term
- `C`: regularization parameter
- `ξ_i, ξ_i*`: slack variables for errors above/below tube
- `ε`: tube width (insensitivity zone)

## Support Vectors in Regression

Unlike SVM classification where support vectors lie on/inside margins, SVR support vectors are:

- Points **outside the ε-tube** (errors > ε)
- Points **exactly on the tube boundary** (errors = ε)
- Points **inside the tube do NOT influence** the solution

The prediction function:
```
f(x) = Σ α_i * K(x_i, x) + b
```
Where only support vectors have non-zero α_i.

## Kernel Trick for Non-Linear Regression

Map input space to high-dimensional feature space via kernel function:

```
K(x_i, x_j) = φ(x_i) · φ(x_j)
```

Prediction becomes:
```
f(x) = Σ α_i * K(x_i, x) + b
```

No explicit φ(x) computation needed — kernel computes dot product implicitly.

## R² Adaptation for SVR (sklearn's score)

sklearn's `SVR.score()` implements standard R²:

```python
from sklearn.svm import SVR
from sklearn.metrics import r2_score

svr = SVR(kernel='rbf', C=100, epsilon=0.1)
svr.fit(X_train, y_train)

# R² score (default scoring method)
r2 = svr.score(X_test, y_test)  # Same as r2_score(y_test, svr.predict(X_test))
```

**R² Interpretation:**
- R² = 1: Perfect prediction
- R² = 0: Predicts mean of y_train
- R² < 0: Worse than predicting the mean

**SVR-Specific Consideration:** R² doesn't account for ε-tube — a model can have modest R² but excellent practical performance if errors are within acceptable ε range.

## MSE/RMSE Evaluation

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

y_pred = svr.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)

# Custom ε-based metric
def epsilon_accuracy(y_true, y_pred, epsilon):
    return np.mean(np.abs(y_true - y_pred) <= epsilon)

eps_acc = epsilon_accuracy(y_test, y_pred, epsilon=0.1)
```

**When to use each:**
- **MSE/RMSE**: Emphasizes large errors (outliers penalized heavily)
- **MAE**: Robust to outliers, matches ε-insensitive philosophy
- **ε-accuracy**: Percentage of predictions within acceptable error

## C Parameter (Trade-off: Tube Width vs. Errors)

Controls the penalty for points outside the ε-tube:

```
Small C  →  Wide margin, more support vectors, smoother function, higher bias, lower variance
Large C  →  Narrow margin, fewer support vectors, complex function, lower bias, higher variance
```

### Effect Visualization

```
C = 0.1:  ----flat----  (high bias, underfitting)
C = 1:    ----moderate----  
C = 100:  ----wiggly----  (high variance, overfitting)
C = 1000: ----very-wiggly----  (extreme overfitting)
```

### Practical Tuning

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'C': [0.1, 1, 10, 100, 1000],
    'epsilon': [0.01, 0.1, 0.5, 1.0]
}

grid = GridSearchCV(SVR(kernel='rbf'), param_grid, cv=5, scoring='neg_mean_squared_error')
grid.fit(X_train, y_train)
```

## ε Parameter (Tube Width)

Defines the width of the ε-insensitive tube:

```
Small ε  →  Narrow tube, more points outside (more support vectors), stricter fit
Large ε  →  Wide tube, fewer points outside (fewer support vectors), looser fit
```

### ε Selection Heuristics

```python
# Heuristic 1: Percentile of target standard deviation
epsilon = 0.1 * np.std(y_train)

# Heuristic 2: Based on desired accuracy
# If you need ±5 units accuracy, set epsilon ≈ 5

# Heuristic 3: Grid search with C
param_grid = {
    'epsilon': [0.01, 0.05, 0.1, 0.2, 0.5, 1.0],
    'C': [1, 10, 100]
}
```

### Relationship Between C and ε

| Scenario | C | ε | Result |
|----------|---|---|--------|
| Smooth function, noisy data | Low (1-10) | Moderate (0.1-0.5) | Generalization |
| Precise fit, clean data | High (100+) | Small (0.01-0.1) | Accurate fit |
| Sparse solution wanted | High | Large | Few support vectors |

## Kernel Choice: Effect on Performance

### Linear Kernel
```
K(x, y) = x · y
```
- **Use when:** Data is linearly related
- **Pros:** Fast, interpretable, few hyperparameters
- **Cons:** Cannot model non-linear relationships
- **Support vectors:** Often many (dense solution)

### RBF Kernel (Radial Basis Function)
```
K(x, y) = exp(-γ * ||x - y||²)
```
- **Use when:** Default choice, non-linear relationships
- **γ effect:**
  - Low γ (0.001): Smooth, gradual changes
  - High γ (10): Highly flexible, local patterns
- **Pros:** Universal approximator, one extra param (γ)
- **Cons:** Computationally heavier, sensitive to γ

### Polynomial Kernel
```
K(x, y) = (γ * x · y + r)^d
```
- **Use when:** Polynomial relationships expected
- **Parameters:**
  - `d` (degree): 2, 3, 4, ... (higher = more complex)
  - `r` (coef0): bias term, typically 0 or 1
- **Pros:** Models specific polynomial orders
- **Cons:** Can overfit, numerical stability issues for high d

### Kernel Comparison Table

| Kernel | Parameters | Computation | Non-linear | Risk |
|--------|-----------|-------------|------------|------|
| Linear | None | O(n) | No | Underfitting |
| RBF | γ | O(n²) | Yes | Overfitting if γ too high |
| Polynomial | d, γ, r | O(n²) | Yes | Numerical instability |
| Sigmoid | γ, r | O(n²) | Yes | Less common for SVR |

## Scaling Importance

**SVR is EXTREMELY sensitive to feature scaling** — must scale features and sometimes targets.

### Why Scale?

1. **Kernel functions use distances** — features on different scales dominate
2. **C parameter assumption** — assumes features are similarly scaled
3. **Optimization convergence** — poorly scaled data slows QP solver

```python
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('svr', SVR(kernel='rbf', C=100, epsilon=0.1))
])

pipe.fit(X_train, y_train)
```

### Scaling Guidelines

| Feature Type | Scaling Method |
|-------------|----------------|
| Continuous, Gaussian | StandardScaler |
| Continuous, skewed | RobustScaler or QuantileTransformer |
| Mixed scales (0-1, 0-1000) | StandardScaler (mandatory) |
| Categorical (encoded) | Usually don't scale one-hot, scale others |

**Target Scaling Consideration:**
```python
# Optional: scale targets for better C/ε interpretation
y_scaler = StandardScaler()
y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
y_test_scaled = y_scaler.transform(y_test.reshape(-1, 1)).ravel()
```

## Probabilistic Predictions via Laplace

Standard SVR provides **point predictions only** — no native probability estimates. For uncertainty quantification:

### Laplace Approximation Method

```python
from sklearn.svm import SVR
import numpy as np

class ProbabilisticSVR:
    def __init__(self, kernel='rbf', C=1.0, epsilon=0.1, gamma='scale'):
        self.svr = SVR(kernel=kernel, C=C, epsilon=epsilon, gamma=gamma)
        self.fitted = False
        
    def fit(self, X, y):
        self.svr.fit(X, y)
        self.X_train = X
        self.y_train = y
        
        # Estimate noise variance via residuals
        residuals = y - self.svr.predict(X)
        self.sigma2 = np.var(residuals)
        
        self.fitted = True
        return self
    
    def predict(self, X, return_std=False):
        y_pred = self.svr.predict(X)
        if not return_std:
            return y_pred
        
        # Approximate predictive variance (simplified Laplace)
        # For RBF kernel, variance depends on kernel similarity to training points
        if self.svr.kernel == 'rbf':
            gamma = self.svr.gamma_
            K_test_train = np.exp(-gamma * self._sq_dist(X, self.X_train))
            # Simplified: variance proportional to distance from training data
            var = self.sigma2 * (1 + np.sum(K_test_train**2, axis=1))
        else:
            var = np.full(len(X), self.sigma2)
        
        return y_pred, np.sqrt(var)
    
    def _sq_dist(self, X1, X2):
        """Squared distance matrix between X1 and X2"""
        X1_norm = np.sum(X1**2, axis=1)[:, np.newaxis]
        X2_norm = np.sum(X2**2, axis=1)[np.newaxis, :]
        return X1_norm + X2_norm - 2 * X1 @ X2.T
```

### Limitations of Laplace Approximation for SVR

- Not natively supported (unlike SVC `probability=True`)
- Requires additional assumptions about noise distribution
- Often better to use **Quantile SVR** (see below) for uncertainty

## Quantile Regression via SVR

SVR can be adapted for quantile regression by using asymmetric ε-insensitive loss:

### Pinball Loss (Quantile SVR)

```python
from sklearn.svm import SVR
from sklearn.base import BaseEstimator, RegressorMixin

class QuantileSVR(BaseEstimator, RegressorMixin):
    """
    Quantile regression using SVR with asymmetric epsilon-insensitive loss.
    For quantile q, minimizes:
        Σ max(q*error, (q-1)*error) subject to ε-tube
    """
    def __init__(self, quantile=0.5, C=1.0, epsilon=0.1, kernel='rbf'):
        self.quantile = quantile
        self.C = C
        self.epsilon = epsilon
        self.kernel = kernel
        self.model_lower = None
        self.model_upper = None
        
    def fit(self, X, y):
        # For quantile q, we solve two problems:
        # 1. Upper bound: use q in asymmetric loss (approximated)
        # 2. Lower bound: use 1-q
        
        # Approximation: Train with modified epsilon
        # True quantile SVR requires custom QP solver
        # This is a simplified version using standard SVR
        
        self.model = SVR(kernel=self.kernel, C=self.C, epsilon=self.epsilon)
        self.model.fit(X, y)
        return self
    
    def predict(self, X):
        return self.model.predict(X)

# Practical approach: Use scipy for true quantile SVR
# Or use sklearn's QuantileRegressor for comparison
```

### Practical Quantile Regression with SVR

For true quantile regression, modify the optimization problem:

```python
# Upper quantile (90%)
svr_90 = SVR(kernel='rbf', C=10, epsilon=0.1)
# Train on y + offset for upper bound

# Lower quantile (10%)  
svr_10 = SVR(kernel='rbf', C=10, epsilon=0.1)
# Train on y - offset for lower bound
```

**Better Alternative:** Use `sklearn's QuantileRegressor` or `LightGBM/XGBoost` with quantile objective if quantile regression is primary goal.

## Summary: Parameter Effects

| Parameter | Increase Effect | Decrease Effect | Typical Range |
|-----------|----------------|-----------------|---------------|
| **C** | More complex, overfitting risk | Smoother, underfitting risk | 0.1 - 1000 |
| **ε** | Fewer support vectors, looser fit | More support vectors, tighter fit | 0.01 - 1.0 |
| **γ (RBF)** | More local, overfitting | Smoother, underfitting | 0.001 - 10 (or 'scale') |
| **d (poly)** | Higher-order, overfitting | Linear/simpler | 2, 3, 4 |

## References

- Drucker, H., Burges, C., Kaufman, L., Smola, A., & Vapnik, V. (1997). Support vector regression machines. *NIPS*.
- Smola, A. J., & Schölkopf, B. (2004). A tutorial on support vector regression. *Statistics and Computing*.
- sklearn documentation: `sklearn.svm.SVR`
