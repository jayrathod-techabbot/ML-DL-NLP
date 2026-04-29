# Support Vector Machine (SVM) – Interview Questions

## Overview
Comprehensive set of 30 SVM interview questions ranging from Junior to Staff level, covering margin theory, kernels, optimization, and practical considerations.

---

## Junior Level Questions (1-3 Years)

### 1. What is a Support Vector Machine?
**Answer:**
An SVM is a supervised learning algorithm that finds the optimal hyperplane separating classes by maximizing the margin between them. It works for both classification (SVC) and regression (SVR).

**Key Points:**
- Margin-based classifier
- Finds maximum-margin hyperplane
- Uses support vectors to define the boundary
- Can use kernel trick for non-linear problems

### 2. What is the margin in SVM?
**Answer:**
The margin is the distance between the decision boundary (hyperplane) and the closest data points from each class (support vectors). SVM maximizes this margin to achieve better generalization.

**Formula:**
\[\text{Margin} = \frac{2}{\|w\|}\]

**Geometric intuition:** Wider margin → lower model complexity → better generalization (per VC dimension theory).

### 3. What are support vectors?
**Answer:**
Support vectors are the training samples that lie on or inside the margin boundaries. They are the only points that influence the position and orientation of the decision boundary. Removing any non-support vector does not change the model.

**Characteristics:**
- Points with \(0 < \alpha_i < C\) (in soft-margin)
- Lie on the margin (\(\gamma_i = 1\)) or are misclassified
- Critical for defining the hyperplane
- Usually a small fraction of training data

### 4. What is the difference between hard margin and soft margin SVM?
**Answer:**
- **Hard Margin:** Requires perfect separation, no misclassifications allowed. Only works for linearly separable data. Prone to overfitting with noise.
- **Soft Margin:** Allows some misclassifications and margin violations via slack variables (\(\xi_i\)). Controlled by parameter \(C\). Works for non-separable data and provides better generalization.

### 5. What does the C parameter control?
**Answer:**
\(C\) is the regularization parameter that balances:
1. Maximizing margin (\(\frac{1}{2}\|w\|^2\)) 
2. Minimizing classification errors (\(\sum \xi_i\))

- **Small C:** Large margin, more violations allowed, underfitting
- **Large C:** Small margin, few violations, overfitting

**Trade-off:** \(C \uparrow \Rightarrow \text{Margin} \downarrow, \text{Flexibility} \uparrow\)

---

## Intermediate Level Questions (3-7 Years)

### 6. Explain the kernel trick in detail.
**Answer:**
The kernel trick allows SVMs to operate in high-dimensional feature spaces without explicitly computing the transformation \(\phi(\mathbf{x})\).

**Problem:** Computing \(\phi(\mathbf{x}_i)^T\phi(\mathbf{x}_j)\) in high-D is expensive.

**Solution:** Use kernel function \(K(\mathbf{x}_i, \mathbf{x}_j) = \langle \phi(\mathbf{x}_i), \phi(\mathbf{x}_j) \rangle\) that computes dot products in high-D implicitly.

**Example (Polynomial kernel degree 2):**
\[
\phi([x_1, x_2]) = [x_1^2, \sqrt{2}x_1x_2, x_2^2, \sqrt{2c}x_1, \sqrt{2c}x_2, c]
\]
\[
K(\mathbf{x}, \mathbf{y}) = (\mathbf{x}^T\mathbf{y} + c)^2
\]
Avoids computing \(\phi\) explicitly!

### 7. Describe common kernel functions.
**Answer:**

| Kernel | Formula | Parameters | Use Case |
|--------|---------|------------|----------|
| **Linear** | \(K(x,y) = x^Ty\) | None | Linear separation, high-dim sparse data |
| **Polynomial** | \(K(x,y) = (\gamma x^Ty + r)^d\) | \(d, \gamma, r\) | Feature interactions, moderate complexity |
| **RBF/Gaussian** | \(K(x,y) = \exp(-\gamma\|x-y\|^2)\) | \(\gamma\) | Non-linear, default choice |
| **Sigmoid** | \(K(x,y) = \tanh(\gamma x^Ty + r)\) | \(\gamma, r\) | Neural network-like |

**RBF properties:**
- \(\gamma \uparrow\): More complex boundary (each SV has smaller influence)
- \(\gamma \downarrow\): Smoother boundary (each SV has larger influence)
- \(\gamma = \frac{1}{2\sigma^2}\): Related to Gaussian width \(\sigma\)

### 8. Derive the dual formulation of SVM.
**Answer:**
**Primal problem:**
\[\min_{w,b,\xi} \frac{1}{2}\|w\|^2 + C\sum_{i=1}^n \xi_i\]
Subject to: \(y_i(w^Tx_i + b) \geq 1 - \xi_i, \quad \xi_i \geq 0\)

**Lagrangian:**
\[L(w,b,\xi,\alpha,r) = \frac{1}{2}\|w\|^2 + C\sum_i \xi_i - \sum_i \alpha_i[y_i(w^Tx_i+b)-1+\xi_i] - \sum_i r_i\xi_i\]

**KKT conditions:**
- \(\frac{\partial L}{\partial w} = 0 \Rightarrow w = \sum_i \alpha_i y_i x_i\)
- \(\frac{\partial L}{\partial b} = 0 \Rightarrow \sum_i \alpha_i y_i = 0\)
- \(\frac{\partial L}{\partial \xi_i} = 0 \Rightarrow C = \alpha_i + r_i\)
- \(\alpha_i \geq 0, r_i \geq 0\)
- Complementary slackness: \(\alpha_i[y_i(w^Tx_i+b)-1+\xi_i] = 0\)

**Dual problem:**
\[\max_{\alpha} \sum_{i=1}^n \alpha_i - \frac{1}{2}\sum_{i=1}^n\sum_{j=1}^n \alpha_i\alpha_j y_i y_j K(x_i, x_j)\]
Subject to: \(0 \leq \alpha_i \leq C, \quad \sum_i \alpha_i y_i = 0\)

### 9. What are the KKT conditions for SVM?
**Answer:**
1. **Primal feasibility:** \(y_i(w^Tx_i+b) \geq 1-\xi_i, \quad \xi_i \geq 0\)
2. **Dual feasibility:** \(\alpha_i \geq 0, \quad r_i \geq 0\)
3. **Complementary slackness:** \(\alpha_i[y_i(w^Tx_i+b)-1+\xi_i] = 0\), \(r_i\xi_i = 0\)
4. **Stationarity:** \(w = \sum \alpha_i y_i x_i\) and \(\sum \alpha_i y_i = 0\)

**Interpretation:**
- \(\alpha_i = 0 \Rightarrow y_i f(x_i) > 1\): Point outside margin, correctly classified
- \(0 < \alpha_i < C \Rightarrow y_i f(x_i) = 1\): Point on margin boundary (SV)
- \(\alpha_i = C \Rightarrow y_i f(x_i) \leq 1\): Point inside margin or misclassified

### 10. How does SVM handle multi-class classification?
**Answer:**
Two main strategies:

**One-vs-Rest (OvR):**
- Train \(K\) binary classifiers
- Class \(k\): Positive = class \(k\), Negative = all others
- Prediction: \(\hat{y} = \arg\max_k f_k(x)\)
- Pros: Simple, \(K\) classifiers
- Cons: Imbalanced training sets per classifier

**One-vs-One (OvO):**
- Train \(K(K-1)/2\) binary classifiers
- Each pair of classes gets a classifier
- Prediction: Voting (class with most wins)
- Pros: Balanced training sets
- Cons: \(O(K^2)\) classifiers, slower prediction

**Native multi-class SVM:** Extensions like Crammer-Singer (single optimization problem)

### 11. Why is feature scaling important for SVM?
**Answer:**
SVM uses distance-based optimization (margin depends on \(\|w\|\)). Unscaled features distort geometry:

**Example:**
- Feature 1: range [0, 1000]
- Feature 2: range [0, 0.01]

Distance dominated by Feature 1 → decision boundary nearly ignores Feature 2.

**Scaling methods:**
- **StandardScaler:** Mean=0, std=1 (most common)
- **MinMaxScaler:** Range [0, 1] or [-1, 1] (good for bounded features)
- **Normalization:** L2 norm = 1 (good for text, sparse data)

### 12. How do you tune SVM hyperparameters?
**Answer:**
Key hyperparameters: \(C\), kernel parameters (\(\gamma\), degree, coef0)

**Method:** Grid search with cross-validation

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'C': [0.1, 1, 10, 100],
    'kernel': ['rbf', 'poly'],
    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
    'degree': [2, 3, 4]  # for poly
}

grid = GridSearchCV(SVC(), param_grid, cv=5, scoring='accuracy')
grid.fit(X_train, y_train)
```

**Best practices:**
1. Start with linear kernel (baseline)
2. Try RBF (most common non-linear)
3. Search \(C\) logarithmically: \([10^{-3}, 10^3]\)
4. Search \(\gamma\) logarithmically: \([10^{-3}, 10^3]\)
5. Consider using `class_weight='balanced'` for imbalanced data

### 13. What is Platt scaling?
**Answer:**
Method to convert SVM decision values to probabilities.

Fits a logistic regression to decision function outputs:
\[P(y=1|x) = \frac{1}{1 + \exp(Af(x) + B)}\]
where \(f(x) = w^Tx + b\) is the SVM decision function.

**Implementation:**
- Uses 5-fold CV internally (in sklearn) to avoid overfitting
- Trains logistic model on out-of-fold decision values
- Parameters \(A, B\) learned via maximum likelihood

**Limitations:**
- Assumes sigmoid-shaped miscalibration
- May not work well with severe miscalibration (use isotonic regression instead)
- Can produce extreme probabilities near 0 or 1

---

## Advanced Level Questions (7+ Years)

### 14. Derive the relationship between ||w|| and margin.
**Answer:**
For linearly separable data, margin boundaries are:
\[w^Tx + b = +1\]
\[w^Tx + b = -1\]

**Distance between parallel hyperplanes:**
Difference in intercept: \((1 - (-1)) / \|w\| = 2/\|w\|\)

**Proof:**
Take two points \(x_+, x_-\) on each boundary:
\[w^Tx_+ + b = 1\]
\[w^Tx_- + b = -1\]

Difference: \(w^T(x_+ - x_-) = 2\)

Distance between points = \(\|x_+ - x_-\| = \frac{\|w^T(x_+ - x_-)\|}{\|w\|}\) (geometric projection)

Margin \(= \frac{|w^T(x_+ - x_-)|}{\|w\|} = \frac{2}{\|w\|}\)

**Key insight:** Minimizing \(\|w\|\) maximizes margin.

### 15. Why is SVM more robust to outliers with soft margin?
**Answer:**
With hard margin, any outlier forces the boundary to adjust drastically.

With soft margin (slack variables \(\xi_i\)):
\[\min \frac{1}{2}\|w\|^2 + C\sum_i \xi_i\]

Each outlier contributes linearly (\(C\xi_i\)) to the objective, not quadratically. Large margin violations are penalized but don't dominate.

**Intuition:**
- Margin is determined by most data (robust)
- Outliers given "free passes" with cost \(C\xi_i\)
- Can set \(C\) small to ignore moderate outliers

### 16. Explain Mercer's condition for kernels.
**Answer:**
A function \(K(x, y)\) is a valid kernel (Mercer kernel) iff:

1. **Symmetric:** \(K(x, y) = K(y, x)\)
2. **Positive semi-definite:** For any set \(\{x_1, ..., x_n\}\), kernel matrix \(K_{ij} = K(x_i, x_j)\) has non-negative eigenvalues

**Why it matters:**
If Mercer's condition holds, there exists a feature mapping \(\phi\) such that:
\[K(x, y) = \langle \phi(x), \phi(y) \rangle\]

This ensures the dual optimization problem is convex (has global optimum).

**Common valid kernels:**
- Linear: \(x^Ty\)
- Polynomial: \((x^Ty + c)^d\)
- RBF: \(\exp(-\gamma\|x-y\|^2)\)
- Sigmoid: Valid only for certain parameters (not always PSD)

**Composition rules:**
- Sum of kernels = kernel
- Product of kernels = kernel  
- Scaling by \(c > 0\) = kernel

### 17. How does SVM compare to logistic regression?
**Answer:**

| Property | SVM | Logistic Regression |
|----------|-----|--------------------|
| **Loss** | Hinge loss | Log loss |
| **Output** | Distance to hyperplane | Probability |
| **Focus** | Margin (local: support vectors) | All data points |
| **Outliers** | Robust (soft margin) | Sensitive |
| **Kernel trick** | Yes | Possible but uncommon |
| **Interpretability** | Harder (kernel space) | Easier (feature coefficients) |
| **Probabilities** | Requires calibration | Native |
| **Non-linear** | Kernel trick | Feature engineering |
| **Large datasets** | Slow (O(n²) to O(n³)) | Fast |

**When to use:**
- **SVM:** Small/medium datasets, clear margin, non-linear boundaries
- **Logistic Regression:** Large datasets, probability outputs, interpretability needed

### 18. What is the VC dimension of SVM?
**Answer:**
VC dimension measures model complexity (capacity to shatter points).

**For linear SVM in \(\mathbb{R}^d\):**
\[\text{VC-dim} = d + 1\]

Same as linear classifiers.

**With kernel trick:**
VC-dimension depends on feature space dimension, which can be infinite (RBF kernel). However, the margin provides regularization that controls effective complexity.

**Margin-based bound:**
For data with radius \(R\) and margin \(\gamma\):
\[\text{VC-dim} \leq \min\left(\frac{R^2}{\gamma^2}, d\right) + 1\]

**Interpretation:**
- Larger margin \(\gamma\) → lower VC-dimension → better generalization
- Explains why maximizing margin improves generalization

### 19. Explain Sequential Minimal Optimization (SMO).
**Answer:**
Efficient algorithm for training SVMs by breaking large QP into smallest possible subproblems.

**Key idea:**
Instead of optimizing all \(\alpha_i\) simultaneously (expensive), optimize 2 variables at a time analytically.

**Why 2 variables?**
Constraint: \(\sum_i \alpha_i y_i = 0\)
- With 1 variable, constraint fixes it (no optimization)
- With 2 variables, can satisfy constraint while optimizing

**SMO steps:**
1. Select two \(\alpha\)s to optimize (heuristic)
2. Fix all other \(\alpha\)s
3. Solve 2-variable QP analytically (closed form)
4. Update threshold \(b\)
5. Repeat until convergence (KKT conditions satisfied)

**Advantages:**
- No matrix inversion (unlike standard QP)
- Memory efficient (no large kernel matrix)
- Fast convergence in practice

**Implementation:** Used in LIBSVM, sklearn's SVC

### 20. How do you handle large-scale SVM training?
**Answer:**
**When n > 10,000:**

1. **Linear SVM (liblinear):**
   - Coordinate descent, O(n) per iteration
   - Scales to millions of samples

2. **Stochastic Gradient Descent:**
   - SGDClassifier with hinge loss
   - Online learning, constant memory

3. **Approximate kernels:**
   - Nystroem approximation: \(K \approx ZZ^T\)
   - Random Fourier Features (for RBF)
   - Train linear SVM on transformed features

4. **Ensemble methods:**
   - Train SVM on subsets, combine predictions

5. **Decomposition methods:**
   - LIBLINEAR, Pegasos
   - Working set selection

**Code example (SGD):**
```python
from sklearn.linear_model import SGDClassifier

sgd_svm = SGDClassifier(
    loss='hinge',
    alpha=1/(n_samples * C),
    max_iter=1000,
    tol=1e-3
)
sgd_svm.fit(X_large, y_large)
```

---

## Expert Level Questions (10+ Years)

### 21. Derive the representer theorem for SVM.
**Answer:**
**Theorem:** The solution to SVM dual problem can be written as:
\[w = \sum_{i=1}^n \alpha_i y_i \phi(x_i)\]

**Implication:** Optimal \(w\) is a linear combination of mapped training points.

**Proof sketch:**
From Lagrangian, stationarity gives:
\[w = \sum_i \alpha_i y_i \phi(x_i)\]

Thus, any dot product in optimization can be written as:
\[w^T\phi(x) = \sum_i \alpha_i y_i K(x_i, x)\]

Decision function depends only on kernel evaluations, not explicit \(\phi\).

**Why it matters:**
- Justifies kernel trick mathematically
- Shows solution lives in span of training data
- Foundation for kernel methods in general

### 22. What is the connection between SVM and regularization theory?
**Answer:**
SVM can be viewed as Tikhonov regularization with hinge loss:

\[\min_f \underbrace{\frac{1}{n}\sum_{i=1}^n \max(0, 1 - y_i f(x_i))}_{\text{Empirical risk}} + \lambda \underbrace{\|f\|_{\mathcal{H}}^2}_{\text{Regularization}}\]

where \(f\) belongs to Reproducing Kernel Hilbert Space (RKHS) \(\mathcal{H}\) with kernel \(K\).

**Key points:**
- Regularization term \(\|f\|_{\mathcal{H}}^2\) controls smoothness
- Larger \(\lambda\) (smaller C) → smoother function
- Representer theorem ensures finite-dimensional solution
- Connects SVM to broader regularization framework

### 23. How does SVM relate to ridge regression?
**Answer:**
Both are regularized linear models, but with different losses:

**Ridge regression:**
\[\min_w \|Xw - y\|^2 + \lambda\|w\|^2\]
Squared loss (sensitive to outliers)

**SVM (primal, without slack):**
\[\min_{w,b} \sum_i \max(0, 1 - y_i(w^Tx_i + b)) + \lambda\|w\|^2\]
Hinge loss (robust to outliers)

**Connection via squared hinge loss:**
\[\min_{w,b} \sum_i \max(0, 1 - y_i(w^Tx_i + b))^2 + \lambda\|w\|^2\]
Differentiable version, closer to ridge

**Geometric interpretation:**
- Ridge: Shrinks coefficients toward zero
- SVM: Maximizes margin (shrinks \(\|w\|\))

### 24. What is the bias-variance tradeoff in SVM?
**Answer:**
**High bias (underfitting):**
- Linear kernel on non-linear data
- Very small C (large margin)
- High \(\gamma\) for RBF (too smooth)
- Symptoms: High training error, high test error

**High variance (overfitting):**
- High-degree polynomial kernel
- Very large C (small margin)
- Very small \(\gamma\) for RBF (too complex)
- Symptoms: Low training error, high test error

**Regularization:**
- C ↑ → variance ↑, bias ↓
- \(\gamma\) (RBF) ↓ → variance ↓, bias ↑
- Kernel choice controls capacity

**Validation:** Use learning curves to diagnose

### 25. Explain the geometry of kernel transformations.
**Answer:**
**Linear → Polynomial:**
Adds interaction terms: \(x_1, x_2 \rightarrow x_1, x_2, x_1^2, x_1x_2, x_2^2\)
Creates curved decision boundaries in original space

**Linear → RBF:**
Implicitly maps to infinite-dimensional space
Each point becomes a Gaussian "bump"
Decision boundary = weighted sum of bumps

**Visual intuition:**
```
Original space (2D):        Feature space (3D after RBF):
  ○   ●                          z
                                ↑
  ●   ○                          |    ●●●●●  
                                  |    ●   ●
      ───                         |   ●     ●
                                  |  ●       ●
    Not separable                | ●    ○    ●
                                  |  ●       ●
                                  |   ●     ●
                                  |    ●   ●    ○○
                                  |    ○○○○
                                  |
Decision boundary:               |
  Cannot separate                ●●●●●●●●●●●
  with line                      | (transformed)
```

**Key insight:** Kernel trick computes distances in high-D without leaving original space.

### 26. How does SVM handle probability calibration?
**Answer:**
SVM decision values are not well-calibrated probabilities. Two main methods:

**Platt Scaling (default in sklearn):**
\[P(y=1|x) = \frac{1}{1 + \exp(Af(x) + B)}\]
- Logistic regression on decision values
- Parameters A, B learned via MLE on validation set
- Uses 5-fold CV internally to avoid overfitting
- Fast, parametric

**Isotonic Regression:**
- Non-parametric, more flexible
- Piecewise-constant non-decreasing function
- Better for complex miscalibration
- Requires more data
- More prone to overfitting

**When to use:**
- Platt: Default, sigmoid-shaped calibration error
- Isotonic: Large datasets, complex calibration errors

**Evaluation:**
- Brier score
- Expected Calibration Error (ECE)
- Reliability diagrams

### 27. What are the limitations of SVM?
**Answer:**

**Computational:**
- Training: O(n²) to O(n³) time complexity
- Memory: O(n²) for kernel matrix
- Not scalable to very large datasets (>100K samples)

**Practical:**
- Requires careful feature scaling
- Hyperparameter tuning can be expensive
- Black-box model (hard to interpret, especially with kernels)
- No native probability outputs
- Sensitive to choice of kernel and parameters

**Theoretical:**
- Assumes data is separable or nearly separable
- Performance degrades with heavy noise
- Doesn't handle missing data naturally

**Alternatives:**
- Random Forest: Faster, handles mixed data, interpretable
- XGBoost/LightGBM: Fast, scalable, often better accuracy
- Neural Networks: Very large datasets, automatic feature learning

### 28. How does SVM compare to neural networks?
**Answer:**

| Aspect | SVM | Neural Networks |
|--------|-----|-----------------|
| **Architecture** | Fixed (kernel choice) | Flexible (layers, neurons) |
| **Training** | Convex optimization | Non-convex, multiple optima |
| **Global optimum** | Guaranteed | Not guaranteed |
| **Scalability** | Poor (large n) | Excellent |
| **Interpretability** | Low | Very low |
| **Feature engineering** | Kernel choice | Architecture design |
| **Computational cost** | High (kernel) | High (backprop) |
| **Probabilities** | Requires calibration | Native (softmax) |
| **Theory** | Strong (VC dimension) | Limited (empirical) |
| **Best for** | Small/medium data | Very large data |

**Deep Learning advantages:**
- Automatic feature learning
- Scalability to millions of samples
- State-of-the-art on complex tasks (vision, NLP)
- Transfer learning

**SVM advantages:**
- Strong theoretical guarantees
- Convex optimization (no hyperparameter tuning for local minima)
- Better for small/medium datasets
- Interpretable via support vectors

### 29. Explain the connection to maximum margin classifier.
**Answer:**
SVM is the realization of Vapnik's maximum margin classifier:

**Optimization:**
\[\min_{w,b} \frac{1}{2}\|w\|^2\]
Subject to: \(y_i(w^Tx_i + b) \geq 1\)

**Margin:** \(\gamma = 1/\|w\|\)

**Why maximum margin?**
1. **Structural Risk Minimization (SRM):**
   - VC dimension ∝ 1/γ²
   - Larger margin → lower VC-dimension → better generalization bound

2. **Robustness:**
   - Maximum distance to closest points
   - Less sensitive to small perturbations

3. **Uniqueness:**
   - Convex optimization → unique global optimum
   - No local minima issues

**Statistical learning theory bound:**
\[R(h) \leq \hat{R}(h) + \sqrt{\frac{d(\log(2n/d) + 1) - \log(\eta/4)}{n}}\]
where d = VC-dimension, n = training size

For SVM: d ∝ 1/γ² → larger margin → tighter bound

### 30. When should you choose SVM over other classifiers?
**Answer:**

**Choose SVM when:**
1. **Dataset size is moderate** (1,000 < n < 10,000)
2. **Clear margin exists** between classes
3. **Non-linear decision boundary** needed (kernel trick)
4. **High-dimensional but not sparse** (p < 10,000)
5. **Theoretical guarantees** important
6. **Interpretable via support vectors** desirable
7. **Text classification** with linear kernel

**Don't choose SVM when:**
1. **Very large datasets** (n > 100,000) → Use XGBoost, NN
2. **Probability estimates critical** → Use logistic regression
3. **Interpretability crucial** → Use decision trees
4. **Heavy noise/outliers** → Use Random Forest
5. **Image/signal data** → Use CNN
6. **Sequential/temporal data** → Use RNN/Transformers

**Hybrid approach:**
- Use SVM as component in ensemble
- Use SVM for feature extraction
- Compare with simpler models first (Occam's razor)

**Rule of thumb hierarchy:**
```
n < 1K samples: SVM, kNN
1K < n < 10K: SVM (with kernel), Random Forest
10K < n < 100K: Random Forest, XGBoost
n > 100K: Neural Networks, XGBoost
```

---

## Practical Tips & Common Pitfalls

### Interview Red Flags (What Not to Do)

❌ "SVM always works better than other algorithms"  
✅ "SVM works well for moderate-sized datasets with clear margins"

❌ "Kernel trick always improves performance"  
✅ "Kernel trick helps for non-linear boundaries but risks overfitting"

❌ "Higher C is always better (fits training data better)"  
✅ "Higher C reduces margin and can cause overfitting"

❌ "SVM gives probabilities"  
✅ "SVM gives decision values; requires Platt scaling for probabilities"

❌ "Feature scaling doesn't matter for kernels"  
✅ "All distance-based methods require feature scaling"

### Key Formulas to Memorize

1. **Margin:** \(\gamma = 2/\|w\|\)
2. **Primal objective:** \(\frac{1}{2}\|w\|^2 + C\sum \xi_i\)
3. **Dual objective:** \(\sum \alpha_i - \frac{1}{2}\sum\sum \alpha_i\alpha_j y_i y_j K(x_i, x_j)\)
4. **RBF kernel:** \(K(x,y) = \exp(-\gamma\|x-y\|^2)\)
5. **Polynomial kernel:** \(K(x,y) = (\gamma x^Ty + r)^d\)
6. **Support vectors:** \(0 < \alpha_i < C\)
7. **Decision function:** \(f(x) = \sum \alpha_i y_i K(x_i, x) + b\)

### Quick Reference Card

| Task | Approach |
|------|----------|
| Linear, fast | LinearSVC, liblinear |
| Non-linear, small data | SVC with RBF |
| Large data | SGDClassifier (hinge) |
| Probabilities | SVC with Platt scaling |
| Imbalanced | class_weight='balanced' |
| Feature selection | L1 penalty (LinearSVC) |
| Hyperparameter tuning | GridSearchCV with cv=5 |