# Principal Component Analysis (PCA) – Interview Questions (Junior to Staff)

## Overview
30 essential PCA interview questions progressing from foundational concepts (Junior) to advanced applications and trade-offs (Staff).

---

## Junior Level (Q1-10): Foundations

### Q1. What is PCA in simple terms?
**Expected Answer:**
PCA is a dimensionality reduction technique that transforms correlated variables into uncorrelated principal components. It finds new orthogonal axes that capture maximum variance in the data, ordered by importance.

**Key Points:**
- Unsupervised linear transformation
- Maximizes variance along new axes
- Produces uncorrelated features
- Reduces dimensionality while preserving information

### Q2. What do eigenvalues represent in PCA?
**Expected Answer:**
Eigenvalues represent the amount of variance captured by each principal component. Larger eigenvalue = more variance explained. The ratio of an eigenvalue to the sum of all eigenvalues gives the explained variance ratio.

**Key Points:**
- Lambda_k = variance along PC_k
- Sum Lambda_i = total variance
- EVR_k = Lambda_k / Sum Lambda_i
- Ordered: Lambda_1 >= Lambda_2 >= ... >= Lambda_p >= 0

### Q3. What is the covariance matrix and why is it central to PCA?
**Expected Answer:**
The covariance matrix captures pairwise linear relationships between features. For centered X (n x p), Sigma = (1/(n-1)) X^T X. Its eigenvectors define the principal axes (directions of maximum variance) and eigenvalues give the variance along those directions.

**Key Points:**
- Sigma is symmetric and positive semi-definite
- Diagonal = feature variances
- Off-diagonal = feature covariances
- Eigendecomposition yields PCA solution

### Q4. How does SVD relate to PCA? Which is better?
**Expected Answer:**
For centered X, SVD gives X = U Sigma V^T where V contains principal axes. Lambda_k = sigma_k^2/(n-1). SVD is preferred because: more numerically stable, avoids forming X^T X, more efficient for high dimensions, handles rank deficiency naturally.

**Key Points:**
- SVD is the computational engine of modern PCA
- Use SVD in practice (sklearn.PCA uses SVD)

### Q5. Why is standardization necessary before PCA?
**Expected Answer:**
PCA is sensitive to feature scales. Variables with larger magnitudes dominate regardless of importance. Standardization ensures all features contribute equally. Use correlation matrix for mixed units.

**Key Points:**
- Prevents scale dominance
- Gives equal weight to all features
- Always standardize for mixed units

### Q6. How do you interpret PCA loadings?
**Expected Answer:**
Loadings are correlations between original features and PCs. High |loading| means strong contribution. Sign indicates direction. Used to assign meaning to components.

**Key Points:**
- |loading| > 0.5 = strong contribution
- Consistent sign pattern = thematic grouping

### Q7. How do you choose the number of components?
**Expected Answer:**
Variance threshold: Choose k for target cumulative variance (e.g., 95%). Elbow method: Select k at scree plot elbow. Kaiser criterion: Retain components with eigenvalue > 1.

**Key Points:**
- Trade-off: information retention vs. dimensionality
- Context-dependent choice

### Q8. PCA vs. feature selection?
**Expected Answer:**
Feature selection chooses subset of original features (interpretable). PCA creates new features as linear combinations (captures interactions, maximizes variance). PCA is feature extraction.

### Q9. What is reconstruction error in PCA?
**Expected Answer:**
MSE = ||X - X_hat||^2 where X_hat is reconstruction from k components. In PCA, reconstruction error = average variance of discarded components. Minimizing reconstruction error = maximizing retained variance.

### Q10. When use PCA for visualization?
**Expected Answer:**
For 2D/3D exploration of high-dimensional data with linear structure. Limitations: loses non-linear structure, consider t-SNE/UMAP for non-linear viz.

---

## Mid Level (Q11-20): Practical Applications

### Q11. PCA for anomaly detection?
**Expected Answer:**
Use reconstruction error or score distance. Anomalies have high reconstruction error or extreme scores in PC space.

### Q12. What is whitening?
**Expected Answer:**
Transforms PCA scores to unit variance: Z = T Lambda^{-1/2}. Used in neural network preprocessing, ICA. Trade-off: loses relative variance info.

### Q13. PCA and eigendecomposition relationship?
**Expected Answer:**
For centered X, Sigma = (1/(n-1)) X^T X. Eigendecomposition Sigma = V Lambda V^T gives eigenvectors (principal axes) and eigenvalues (variances).

### Q14. PCA scores vs. loadings?
**Expected Answer:**
Scores (T = X V): transformed data, coordinates in PC space. Loadings (V): eigenvectors, define linear combinations.

### Q15. Can PCA increase classification accuracy?
**Expected Answer:**
Yes, when PCA removes noise, reduces multicollinearity, addresses p >> n. But PCA is unsupervised, may discard label-important variance. Validate.

### Q16. Handle new data with fitted PCA?
**Expected Answer:**
Center with training mean, scale with training std, transform with training eigenvectors. Never refit on test data.

### Q17. Curse of dimensionality and PCA?
**Expected Answer:**
High dimensions: sparse data, distances lose discrimination. PCA reduces effective dimensionality, concentrates signal, reduces overfitting.

### Q18. Communicate PCA to non-technical stakeholders?
**Expected Answer:**
Use analogies (finding themes), focus on interpretation, visualize, relate to outcomes, avoid technical terms.

### Q19. PCA assumptions?
**Expected Answer:**
Linearity, large variance = importance, orthogonality, no outliers. Violations: consider non-linear methods.

### Q20. Why mean-center before PCA?
**Expected Answer:**
Ensures first PC goes through mean and captures variance. Without centering, first PC captures mean differences.

---

## Senior Level (Q21-25): Advanced Concepts

### Q21. PCA for reduction vs. visualization?
**Expected Answer:**
Reduction: keep k for information retention, focus on accuracy. Visualization: strictly 2-3 components, focus on interpretability, accept info loss.

### Q22. PCA vs. linear regression?
**Expected Answer:**
PCA unsupervised, minimizes reconstruction error, orthogonal projection. Regression supervised, minimizes prediction error, directional to y. PLS combines.

### Q23. Eckart-Young theorem?
**Expected Answer:**
Best rank-k approximation minimizing Frobenius norm is truncated SVD. Proves PCA minimizes reconstruction error among linear projections.

### Q24. Validate k sufficient?
**Expected Answer:**
Cross-val reconstruction error, downstream task performance, parallel analysis, bootstrap, cumulative variance, scree elbow.

### Q25. Computational complexities?
**Expected Answer:**
n >> p: O(n p^2 + p^3). p >> n: O(n^2 p). k small: O(n p log k). Streaming: O(batch p k).

---

## Staff Level (Q26-30): Strategic

### Q26. When PCA bad choice?
**Expected Answer:**
Non-linear structure, variance not signal, interpretability critical, categorical data, outliers, concept drift. Use kernel PCA, supervised methods, robust PCA.

### Q27. Compare PCA, t-SNE, UMAP?
**Expected Answer:**
PCA linear fast interpretable reduction. t-SNE non-linear slow viz. UMAP non-linear fast viz+features.

### Q28. Why PCA maximizes variance?
**Expected Answer:**
Max projection variance: max v^T Sigma v s.t. v^T v = 1. Lagrangian gives eigenproblem. Maximizing variance = minimizing reconstruction error.

### Q29. PCA anomaly detection at scale?
**Expected Answer:**
Robust statistics, incremental PCA, threshold on reconstruction error, flag violations. Scalability: incremental/batch/randomized/distributed.

### Q30. PCA vs. autoencoders?
**Expected Answer:**
PCA linear simple interpretable fast closed-form. Autoencoder non-linear complex black-box slow training many hyperparameters. PCA for linear, autoencoder for complex.

---

## Scoring: Junior 7+, Mid 7+, Senior 7+, Staff 7+

*Version 1.0 | 2026-04-24*