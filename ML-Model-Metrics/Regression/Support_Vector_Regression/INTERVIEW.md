# Support Vector Regression (SVR) - Interview Questions

## Junior Level (Years 0-2)

### 1. What is the ε-insensitive loss function in SVR?

The ε-insensitive loss function ignores errors within a tube of width ε around the predicted value. Only errors exceeding ε contribute to the loss: Lε(y, f(x)) = max(0, |y - f(x)| - ε). This makes SVR robust to small errors and outliers within the tube.

### 2. How does SVR differ from ordinary linear regression?

| Aspect | OLS Linear Regression | SVR |
|--------|---------------------|-----|
| Loss function | Squared error (all points matter) | ε-insensitive (only points outside ε-tube) |
| Outliers | Highly sensitive | Robust (if within ε) |
| Solution | Uses all data points | Sparse (only support vectors) |
| Complexity | O(N) or O(N²) | O(N²) to O(N³) |

### 3. What are support vectors in SVR?

Support vectors in SVR are data points that lie **outside or on the boundary** of the ε-tube. These are the only points that influence the regression function. Points inside the tube have zero contribution (α = 0). The prediction is: f(x) = Σ α_i * K(x_i, x) + b, where only support vectors have non-zero α_i.

### 4. Why is feature scaling critical for SVR?

SVR uses kernel functions that compute distances between data points. If features are on different scales, the feature with larger magnitude dominates the distance calculation. For example, if feature A ranges [0,1] and feature B ranges [0,1000], feature B will dominate the RBF kernel: K(x,y) = exp(-γ * ((x_A-y_A)² + (x_B-y_B)²)). Always use StandardScaler or RobustScaler before SVR.

### 5. What is the effect of the C parameter in SVR?

C controls the trade-off between achieving flatness (smooth function) and tolerating deviations larger than ε:
- **Small C**: Allows more violations, smoother function, potentially underfits
- **Large C**: Penalizes violations heavily, complex function, potentially overfits

Formula: minimize (1/2)||w||² + C * Σ(ξ_i + ξ_i*)

### 6. What is the effect of the ε parameter?

ε defines the width of the insensitive tube:
- **Small ε**: Narrow tube, more points outside (more support vectors), tighter fit
- **Large ε**: Wide tube, fewer points outside (fewer support vectors), looser fit

Choosing ε: Often set to 5-10% of the target standard deviation or desired prediction accuracy.

### 7. When should you use linear kernel vs. RBF kernel in SVR?

**Linear kernel**: Use when the relationship is approximately linear, data is high-dimensional, or you need fast training/prediction.

**RBF kernel**: Use as default for non-linear relationships. It's a universal approximator with one extra parameter (γ). Most common choice for SVR.

Quick test: Fit linear model first (LinearSVR). If it performs poorly, switch to RBF.

### 8. How do you evaluate SVR performance?

```python
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import numpy as np

svr = SVR(kernel='rbf', C=100, epsilon=0.1)
svr.fit(X_train, y_train)
y_pred = svr.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

# SVR-specific: percentage within ε
epsilon_acc = np.mean(np.abs(y_test - y_pred) <= svr.epsilon)
```

### 9. What is the kernel trick in SVR?

The kernel trick allows SVR to operate in high-dimensional feature spaces without explicitly computing the transformation. Instead of computing φ(x), we directly compute K(x, y) = φ(x) · φ(y). This enables non-linear regression while keeping computations manageable. Example: RBF kernel implicitly maps to infinite-dimensional space.

### 10. Can SVR handle categorical variables directly?

No. SVR requires numerical input. Categorical variables must be encoded using:
- One-hot encoding (for nominal categories)
- Ordinal encoding (for ordered categories)
- Target encoding (advanced, with caution)

Tree-based models handle categorical variables natively, which is one advantage they have over SVR.

## Intermediate Level (Years 2-5)

### 11. Explain the dual formulation of SVR and why it's important.

The primal SVR formulation is:

```
minimize: (1/2)||w||² + C * Σ (ξ_i + ξ_i*)
subject to: y_i - w·x_i - b ≤ ε + ξ_i
            w·x_i + b - y_i ≤ ε + ξ_i*
            ξ_i, ξ_i* ≥ 0
```

The dual formulation (via Lagrange multipliers) transforms this to:

```
maximize: -½ Σ Σ (α_i - α_i*)(α_j - α_j*)K(x_i, x_j) 
          - ε Σ (α_i + α_i*) + Σ y_i(α_i - α_i*)
subject to: Σ (α_i - α_i*) = 0, α_i, α_i* ∈ [0, C]
```

**Importance**: The dual formulation:
1. Enables the kernel trick (replace x_i·x_j with K(x_i, x_j))
2. Only support vectors (α_i ≠ 0) affect predictions
3. Solves a convex QP problem (guaranteed global optimum)

### 12. How does SVR relate to quadratic programming?

SVR training solves a convex quadratic programming (QP) problem in the dual formulation. The objective is quadratic in α, with linear constraints. Standard solvers include:
- **SMO (Sequential Minimal Optimization)**: Decomposes into smallest QP sub-problems
- **cvxopt**: General convex optimization
- **libsvm**: Uses decomposition methods

The QP problem has 2N variables (α_i and α_i* for each point) with box constraints [0, C], making it solvable in polynomial time.

### 13. Compare SVR with Ridge Regression and Lasso.

| Aspect | SVR | Ridge Regression | Lasso |
|--------|-----|------------------|-------|
| Loss | ε-insensitive | Squared error | Squared error |
| Regularization | L2 on ||w|| | L2 (λ||w||²) | L1 (λ|w|) |
| Feature selection | No (kernel) | No | Yes (sparse) |
| Non-linear | Yes (kernel) | No (linear) | No (linear) |
| Robust to outliers | Yes (ε-tube) | No | No |
| Solution | Sparse (SVs) | Dense | Sparse |

### 14. What is ν-SVR and how does it differ from ε-SVR?

ν-SVR (nu-SVR) is an alternative formulation that uses a parameter ν ∈ (0, 1] to control:
1. The fraction of support vectors (approximately ν)
2. The fraction of errors (points outside tube)

In ε-SVR, you set ε directly (tube width). In ν-SVR, you set ν, and the model automatically determines ε and the number of support vectors.

```python
from sklearn.svm import NuSVR

# ν-SVR: ν controls both margin and fraction of SVs
nusvr = NuSVR(nu=0.1, C=1.0)  # ~10% of points will be SVs
nusvr.fit(X_train, y_train)
```

**Advantage**: Easier to interpret ν (fraction) than ε (absolute tube width).

### 15. How do you perform hyperparameter tuning for SVR?

```python
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.svm import SVR
from scipy.stats import loguniform

# Method 1: Grid Search (exhaustive)
param_grid = {
    'C': [0.1, 1, 10, 100],
    'epsilon': [0.01, 0.1, 0.5],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 'auto', 0.01, 0.1]
}
grid = GridSearchCV(SVR(), param_grid, cv=5, scoring='neg_mean_squared_error')
grid.fit(X_train, y_train)

# Method 2: Randomized Search (faster for large spaces)
param_dist = {
    'C': loguniform(0.01, 1000),  # Log-uniform distribution
    'epsilon': loguniform(0.001, 1),
    'gamma': loguniform(0.0001, 10)
}
rand = RandomizedSearchCV(SVR(kernel='rbf'), param_dist, n_iter=50, cv=5)
rand.fit(X_train, y_train)

# Best parameters
print(grid.best_params_)
```

### 16. Explain the effect of the γ parameter in RBF kernel SVR.

γ controls the influence of a single training point in RBF kernel: K(x, y) = exp(-γ * ||x - y||²)

- **Small γ (e.g., 0.001)**: Wide kernel, points far apart still similar, smooth function, underfitting risk
- **Large γ (e.g., 10)**: Narrow kernel, only very close points similar, complex function, overfitting risk

Rule of thumb: Use γ='scale' (1 / (n_features * X.var())) or grid search.

### 17. Why is SVR not suitable for large datasets?

SVR training has O(N²) to O(N³) time complexity and O(N²) memory complexity due to:
1. Kernel matrix computation: O(N² * d)
2. Quadratic programming: O(N³) in worst case
3. Storage of support vectors: All N potentially

Practical limits:
- N < 1,000: Fast
- N = 10,000: Slow but feasible
- N > 50,000: Consider alternatives (LinearSVR, tree-based, neural nets)

### 18. How does SVR handle multi-output regression?

SVR natively handles single-output regression. For multi-output:
1. **Strategy 1**: Fit separate SVR per output (independent)
2. **Strategy 2**: Use sklearn's `MultiOutputRegressor`

```python
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor

# Multi-output SVR
svr_multi = MultiOutputRegressor(SVR(kernel='rbf'))
svr_multi.fit(X_train, y_train_multi)  # y_train_multi shape: (n_samples, n_outputs)
```

Note: This doesn't model correlations between outputs.

### 19. What are the advantages of SVR over neural networks for small datasets?

| Aspect | SVR | Neural Networks |
|--------|-----|-----------------|
| Data requirement | Works well with small data (N < 1000) | Needs more data |
| Training | Convex optimization (global optimum) | Non-convex (local minima) |
| Hyperparameters | Few (C, ε, kernel) | Many (architecture, learning rate, etc.) |
| Overfitting | Less prone (regularization built-in) | Prone (needs early stopping, dropout) |
| Training time | Predictable | Unpredictable (depends on convergence) |

### 20. How do you interpret SVR feature importance?

SVR with non-linear kernels has no direct feature importance measure. Workarounds:

```python
# Method 1: Permutation importance
from sklearn.inspection import permutation_importance
result = permutation_importance(svr, X_test, y_test, n_repeats=10)
importance = result.importances_mean

# Method 2: For linear SVR, inspect weights
from sklearn.svm import LinearSVR
lin_svr = LinearSVR()
lin_svr.fit(X_train, y_train)
feature_importance = np.abs(lin_svr.coef_)  # Direct weights

# Method 3: SHAP values (model-agnostic)
import shap
explainer = shap.KernelExplainer(svr.predict, X_train[:100])
shap_values = explainer.shap_values(X_test[:10])
```

## Senior/Staff Level (Years 5+)

### 21. Derive the dual formulation of SVR from the primal.

**Primal problem:**
```
minimize: (1/2)||w||² + C * Σ (ξ_i + ξ_i*)
subject to: y_i - w·φ(x_i) - b ≤ ε + ξ_i
            w·φ(x_i) + b - y_i ≤ ε + ξ_i*
            ξ_i, ξ_i* ≥ 0
```

**Step 1: Form Lagrangian with multipliers α_i, α_i* ≥ 0, μ_i, μ_i* ≥ 0:**
```
L = (1/2)||w||² + CΣ(ξ_i+ξ_i*) 
    - Σα_i(ε+ξ_i - y_i + w·φ(x_i) + b)
    - Σα_i*(ε+ξ_i* + y_i - w·φ(x_i) - b)
    - Σμ_i ξ_i - Σμ_i* ξ_i*
```

**Step 2: Take derivatives and set to zero:**
```
∂L/∂w = 0 → w = Σ(α_i - α_i*)φ(x_i)
∂L/∂b = 0 → Σ(α_i - α_i*) = 0
∂L/∂ξ_i = 0 → α_i + μ_i = C
∂L/∂ξ_i* = 0 → α_i* + μ_i* = C
```

**Step 3: Substitute back (KKT conditions):**
```
maximize: -½ΣΣ(α_i - α_i*)(α_j - α_j*)K(x_i,x_j) 
          - εΣ(α_i + α_i*) + Σy_i(α_i - α_i*)
subject to: Σ(α_i - α_i*) = 0
            0 ≤ α_i, α_i* ≤ C
```

This is a convex QP problem solvable by SMO or similar.

### 22. Discuss the representer theorem and its application in SVR.

The representer theorem states that the optimal solution to a regularized empirical risk minimization problem with a reproducing kernel Hilbert space (RKHS) norm penalty can be expressed as a linear combination of kernel functions evaluated at training points:

```
f*(x) = Σ α_i K(x_i, x)
```

**Application to SVR:**
- The regularization term (1/2)||w||² corresponds to RKHS norm
- The ε-insensitive loss is the empirical risk
- Therefore, optimal SVR solution: f(x) = Σ α_i K(x_i, x) + b
- Only support vectors (α_i ≠ 0) contribute

This theorem justifies why SVR can work in infinite-dimensional spaces — we never need to compute φ(x) explicitly.

### 23. How would you implement quantile regression using SVR?

Quantile regression with SVR uses asymmetric ε-insensitive loss:

```python
from sklearn.svm import SVR
from scipy.optimize import minimize
import numpy as np

def quantile_svr_optimize(X, y, quantile, C=1.0, epsilon=0.1):
    """
    Custom QP solver for quantile SVR.
    For quantile q, minimize asymmetric pinball loss.
    """
    n_samples = len(y)
    
    # Simplified approach: modify the epsilon based on quantile
    # True implementation requires custom QP with asymmetric slack variables
    
    # For upper quantile (q > 0.5), penalize negative errors more
    # For lower quantile (q < 0.5), penalize positive errors more
    
    if quantile > 0.5:
        # Upper quantile: use smaller epsilon for positive errors
        svr = SVR(kernel='rbf', C=C, epsilon=epsilon)
        # Weight training: emphasize points that are higher
        sample_weight = np.ones(n_samples)
        sample_weight[y > np.percentile(y, 100*quantile)] = 2.0
        svr.fit(X, y, sample_weight=sample_weight)
    else:
        # Lower quantile
        svr = SVR(kernel='rbf', C=C, epsilon=epsilon)
        sample_weight = np.ones(n_samples)
        sample_weight[y < np.percentile(y, 100*quantile)] = 2.0
        svr.fit(X, y, sample_weight=sample_weight)
    
    return svr

# For true quantile SVR, use:
# - Custom QP formulation with asymmetric slacks
# - Or use sklearn's QuantileRegressor for comparison
```

**Proper approach**: Solve the modified QP with asymmetric slack variables ξ_i^q and ξ_i^(1-q) for quantile q.

### 24. Compare SVR with Gaussian Processes (GP) for regression.

| Aspect | SVR | Gaussian Process |
|--------|-----|------------------|
| Probabilistic | No (point estimates only) | Yes (full distribution) |
| Training complexity | O(N²)-O(N³) | O(N³) |
| Prediction complexity | O(N_sv * d) | O(N_test * N_train²) |
| Kernel selection | Same options | Same + more covariance functions |
| Hyperparameters | C, ε, kernel params | Kernel params, noise variance |
| Optimization | QP (convex) | MLE/MAP (may be non-convex) |
| Uncertainty | Not native | Native (predictive variance) |
| Sparseness | Sparse (few SVs) | Dense (all points) |
| Small data | Excellent | Excellent |

**Choose GP when**: You need uncertainty estimates, have small data, want principled Bayesian approach.
**Choose SVR when**: You want sparse solution, robust to outliers, don't need probabilities.

### 25. Design an SVR system for online/streaming data.

Standard SVR is a batch algorithm. For streaming data:

```python
from sklearn.linear_model import SGDRegressor
import numpy as np

# Approach 1: Approximate with SGD
# SGDRegressor with epsilon_insensitive loss approximates SVR
sgd_svr = SGDRegressor(
    loss='epsilon_insensitive',
    epsilon=0.1,
    penalty='l2',  # Corresponds to C parameter
    alpha=0.01,    # 1/(2*C) relationship
    learning_rate='adaptive'
)

# Online learning
for X_batch, y_batch in data_stream:
    sgd_svr.partial_fit(X_batch, y_batch)

# Approach 2: Window-based SVR (retrain periodically)
class WindowSVR:
    def __init__(self, window_size=1000, retrain_interval=100):
        self.window_size = window_size
        self.retrain_interval = retrain_interval
        self.buffer_X = []
        self.buffer_y = []
        self.svr = None
        self.counter = 0
        
    def partial_fit(self, X, y):
        self.buffer_X.append(X)
        self.buffer_y.append(y)
        self.counter += len(X)
        
        # Keep only recent window
        if len(self.buffer_X) > self.window_size:
            self.buffer_X.pop(0)
            self.buffer_y.pop(0)
        
        # Retrain periodically
        if self.counter >= self.retrain_interval:
            X_all = np.vstack(self.buffer_X)
            y_all = np.concatenate(self.buffer_y)
            self.svr = SVR(kernel='rbf', C=10, epsilon=0.1)
            self.svr.fit(X_all, y_all)
            self.counter = 0
    
    def predict(self, X):
        if self.svr is None:
            raise ValueError("Model not trained yet")
        return self.svr.predict(X)
```

**Limitations**: True SVR doesn't support incremental learning. Use SGD or windowing as approximations.

### 26. Explain the relationship between SVR and SVM classification.

Both originate from Vapnik's statistical learning theory and share:

| Aspect | SVM Classification | SVR |
|--------|-------------------|-----|
| Optimization | Maximize margin | Minimize ε-tube violations |
| Support vectors | Points on/inside margin | Points outside ε-tube |
| Dual formulation | Similar QP structure | Similar QP structure |
| Kernel trick | Same | Same |
| Sparse solution | Yes | Yes |
| Loss function | Hinge loss | ε-insensitive loss |

**Key difference**: SVM classification seeks a decision boundary with maximum margin; SVR seeks a function within an ε-tube. Both use the same mathematical framework (quadratic programming with kernels).

### 27. How would you handle imbalanced regression with SVR?

Imbalanced regression means some output ranges have fewer samples. Solutions:

```python
from sklearn.svm import SVR
from sklearn.utils.class_weight import compute_sample_weight

# Method 1: Sample weighting
# Give more weight to under-represented regions
sample_weight = compute_sample_weight('balanced', y_train)
svr = SVR(kernel='rbf', C=10, epsilon=0.1)
svr.fit(X_train, y_train, sample_weight=sample_weight)

# Method 2: Custom loss weighting by region
# Higher C for under-represented regions
def regional_sample_weight(y, n_bins=10):
    hist, bins = np.histogram(y, bins=n_bins)
    bin_indices = np.digitize(y, bins) - 1
    weights = 1.0 / hist[bin_indices]  # Inverse of frequency
    return weights / weights.mean()  # Normalize

weights = regional_sample_weight(y_train)
svr.fit(X_train, y_train, sample_weight=weights)

# Method 3: Stratified sampling for training
# Ensure all output ranges are represented in training
```

### 28. Critique SVR: When would you NOT recommend it?

**Do NOT use SVR when:**

1. **Large datasets (N > 10,000)**: O(N²)-O(N³) complexity makes it infeasible. Use LinearSVR, tree-based, or neural nets.

2. **Need interpretability**: Kernel SVR is a black box. Use linear models or decision trees for explainability.

3. **Need probability estimates**: SVR gives point predictions only. Use Gaussian Processes or Bayesian methods.

4. **Extrapolation is critical**: SVR extrapolates poorly (RBF → constant, Poly → explodes). Use linear models.

5. **Many categorical features**: SVR requires encoding, tree-based handles natively.

6. **Real-time training requirement**: SVR training is slow. Use online methods (SGD) or pre-trained models.

7. **High-dimensional sparse data**: Linear models or neural nets handle better than kernel SVR.

### 29. Implement a custom kernel for SVR. When would you need this?

```python
from sklearn.svm import SVR
import numpy as np

# Custom kernel: Weighted RBF with different scales per feature
def weighted_rbf_kernel(X, Y, gamma=1.0, weights=None):
    """
    RBF kernel with per-feature weights.
    K(x, y) = exp(-Σ w_i * (x_i - y_i)²)
    """
    if weights is None:
        weights = np.ones(X.shape[1])
    
    # Compute weighted squared distances
    X = np.array(X)
    Y = np.array(Y)
    
    # Efficient computation using broadcasting
    diff = X[:, np.newaxis, :] - Y[np.newaxis, :, :]  # Shape: (n_X, n_Y, n_features)
    weighted_diff_sq = diff**2 * weights  # Apply per-feature weights
    dist_sq = np.sum(weighted_diff_sq, axis=2)  # Sum over features
    
    return np.exp(-gamma * dist_sq)

# Use with SVR
class WeightedRBF_SVR:
    def __init__(self, gamma=1.0, weights=None, C=1.0, epsilon=0.1):
        self.gamma = gamma
        self.weights = weights
        self.C = C
        self.epsilon = epsilon
        self.svr = None
    
    def fit(self, X, y):
        # Define custom kernel function
        def custom_kernel(X1, X2):
            return weighted_rbf_kernel(X1, X2, self.gamma, self.weights)
        
        self.svr = SVR(kernel=custom_kernel, C=self.C, epsilon=self.epsilon)
        self.svr.fit(X, y)
        return self
    
    def predict(self, X):
        return self.svr.predict(X)

# When custom kernels are needed:
# - Domain-specific similarity measures
# - Different feature scaling requirements
# - Non-stationary data (kernel varies with location)
# - Prior knowledge about feature importance
```

### 30. Compare SVR optimization algorithms: SMO vs. other approaches.

**SMO (Sequential Minimal Optimization)**:
- Decomposes QP into smallest sub-problems (2 variables)
- Analytically solves each 2-variable QP
- No matrix storage required (O(N) memory)
- Efficient for medium datasets

**Other approaches**:

| Algorithm | Time | Memory | Use Case |
|-----------|------|--------|----------|
| SMO | O(N²) | O(N) | Medium N, standard choice |
| Interior Point | O(N³) | O(N²) | Small N, exact solution |
| CD (Coordinate Descent) | O(N²) | O(N) | Large N, sparse solution |
| Stochastic Gradient | O(N) | O(1) | Online/large N (approximation) |
| Decomposition methods | O(N²) | O(N²) cache | General purpose |

**libsvm (used by sklearn)** uses SMO-like decomposition:
- Working set of small size (e.g., 2-10 variables)
- Shrinking heuristic to quickly identify non-SVs
- Caching for kernel evaluations

**For large N**: SGDRegressor with epsilon_insensitive loss is a first-order approximation to SVR with O(N) complexity.

---

## Quick Reference: Question Difficulty

| Level | Years | Focus |
|-------|-------|-------|
| Junior | 0-2 | Basics: ε-tube, support vectors, C/ε parameters, scaling, kernel types |
| Intermediate | 2-5 | Dual formulation, QP, hyperparameter tuning, comparison to other methods, practical usage |
| Senior/Staff | 5+ | Mathematical derivations, custom implementations, system design, critique and alternatives |
