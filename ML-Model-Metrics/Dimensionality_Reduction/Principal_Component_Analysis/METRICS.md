# Principal Component Analysis (PCA) – Metrics & Evaluation

## Overview
Principal Component Analysis is an orthogonal linear transformation that converts correlated variables into linearly uncorrelated principal components. This document catalogs all key metrics, evaluation criteria, and mathematical foundations for PCA.

---

## 1. Variance Explained

### Definition
Variance explained quantifies how much of the total dataset variability is captured by each principal component. It represents the eigenvalue (λ) of the covariance matrix normalized by the sum of all eigenvalues.

### Mathematical Formulation
For a dataset with *p* features and covariance matrix **Σ**:

```
Total Variance = Σ λ_i = trace(Σ) = Σ σ²_ii   (i=1 to p)

Variance Explained by PC_k = λ_k / Σ λ_i
```

Where λ_k is the k-th eigenvalue (sorted in descending order).

### Interpretation
- **High variance explained**: Component captures dominant data structure
- **Low variance explained**: Component represents noise or minor variation
- **Cumulative threshold**: Common targets: 70%, 80%, 90%, 95%, 99%

### Properties
1. Sum of all variance explained ratios = 1.0 (100%)
2. Monotonically decreasing: λ₁ ≥ λ₂ ≥ ... ≥ λₚ ≥ 0
3. Scale-dependent: Requires standardization for fair comparison
4. Rotation-invariant: Total variance preserved under orthogonal transformation

---

## 2. Eigenvalues

### Core Meaning
Eigenvalues (λ) measure the magnitude of variance along each principal axis. They are:
- The diagonal elements of the transformed covariance matrix
- The squared singular values from SVD (divided by n-1)
- The radii of the hyperellipsoid representing the data cloud

### Eigenvalue Spectrum
```
λ₁     → Maximum variance direction (PC1)
λ₂     → Second orthogonal maximum (PC2)
...
λₚ     → Minimum variance direction (PCp)
```

### Statistical Significance
- **λ > 0**: Component explains more variance than a single original feature (on average)
- **λ ≈ 0**: Component explains negligible variance (possible collinearity)
- **λ = 0**: Perfect linear dependence (rank deficiency)

### Eigenvalue Decomposition
For covariance matrix **Σ**:
```
Σ v_k = λ_k v_k
```
Where v_k is the k-th eigenvector (principal axis direction).

---

## 3. Principal Components

### Definition
Principal components are the new orthogonal feature axes (eigenvectors) ordered by decreasing eigenvalue. Each PC is a linear combination of original features:

```
PC_k = v_k₁·X₁ + v_k₂·X₂ + ... + v_kp·X_p = v_kᵀ·X
```

### Properties
1. **Orthogonality**: PC_i · PC_j = 0 for i ≠ j (zero correlation)
2. **Variance maximization**: PC1 has maximum variance, PC2 has max variance orthogonal to PC1, etc.
3. **Optimality**: PCA minimizes reconstruction error (MSE) for given dimensionality
4. **Uniqueness**: Directions are unique up to sign flip (±v_k both valid)

### Component Scores
The transformed data in PC space:
```
T = X·V
```
Where T is the score matrix (n × p) and V is the eigenvector matrix (p × p).

---

## 4. Explained Variance Ratio

### Individual Component
```
EVR_k = λ_k / Σ_{i=1}^{p} λ_i
```

Expressed as: [0.0, 1.0] or [0%, 100%]

### Cumulative Explained Variance
```
CEV_k = Σ_{i=1}^{k} λ_i / Σ_{i=1}^{p} λ_i
```

### Typical Targets
| Target | Use Case |
|--------|----------|
| 70-80% | Initial exploration / Fast prototyping |
| 85-90% | General modeling / Feature engineering |
| 95%    | High-fidelity reconstruction |
| 99%    | Near-lossless compression |

### Interpretation Guidelines
- **EVR > 0.20 (20%)**: Dominant component (captures major structure)
- **EVR 0.10–0.20**: Significant component
- **EVR 0.05–0.10**: Moderate component
- **EVR < 0.05**: Minor/noise component

---

## 5. Cumulative Variance

### Plot Characteristics
The cumulative variance plot shows a monotonically increasing curve that asymptotes toward 100%. The "elbow" point indicates diminishing returns in adding more components.

### Elbow Detection Methods
1. **Kneedle algorithm**: Automated elbow detection
2. **Second derivative**: Point of maximum curvature change
3. **Heuristic**: First component below 10% EVR
4. **Threshold-based**: Minimum k for CEV > target

### Practical Example
```
Components:   1    2    3    4    5    p
EVR:         45%  25%  15%   8%   5%  ...
CEV:         45%  70%  85%  93%  98% 100%
```
Optimal k = 3 (captures 85% variance)

---

## 6. Scree Plot

### Definition
A scree plot visualizes eigenvalues (or explained variance) against component number. Named after the geological "scree" (rock debris) that forms an elbow shape.

### Construction
```
x-axis: Component index (1, 2, ..., p)
y-axis: λ_k or EVR_k (linear or log scale)
```

### Interpretation Rules
1. **Sharp elbow**: Clear cutoff point exists
2. **Gradual decline**: Subjective choice required
3. **Plateau**: Components contribute equally (uncorrelated noise)
4. **Scree test**: Retain components above the "elbow"

### Variations
- **Log-scale scree**: Better for wide eigenvalue ranges
- **Broken stick model**: Random expectation baseline
- **Parallel analysis**: Compare to random data eigenvalues

### Scree Plot Example
```
λ
|                           *
|                         *
|                       *
|         *           *
|       *           *
|     *   *       *
|   *   *   *   *
| *   *   *   *   *   ...
+--------------------------> k
  1   2   3   4   5
```
Elbow at k=3

---

## 7. Kaiser Criterion (Eigenvalue > 1)

### Rule Definition
Retain only components with eigenvalue λ_k > 1.0.

### Rationale (Original: Kaiser, 1960)
- Each standardized variable contributes variance = 1.0
- A component should explain more variance than a single original variable
- Based on principal component analysis of correlation matrix (not covariance)

### Applicability
| Data Type | Criterion | Notes |
|-----------|-----------|-------|
| **Correlation matrix** | λ > 1.0 | Valid (variables standardized) |
| **Covariance matrix** | λ > 1.0 | Invalid (scale-dependent) |
| **Standardized data** | λ > 1.0 | Recommended approach |

### Limitations
1. **Over-retention**: Often keeps too many components (Type I error)
2. **Sample size bias**: Sensitive to n (larger n → larger λ)
3. **Rotation effects**: Not valid after rotation (e.g., Varimax)
4. **Non-standardized**: Meaningless for raw covariance matrices

### Modified Criteria
- **λ > mean(λ)**: More conservative
- **λ > 0.7**: Less strict (exploratory research)
- **Parallel analysis**: Compare to random data (more robust)

---

## 8. Reconstruction Error (MSE)

### Definition
Mean Squared Error between original data X and its reconstruction X̂ from k components:

```
X̂ = T_k · V_kᵀ          (project to k-D and back)
MSE = (1/(n·p)) · ||X - X̂||²_F
```

Where ||·||_F is the Frobenius norm.

### Relationship to Eigenvalues
```
MSE = (1/p) · Σ_{i=k+1}^{p} λ_i
```

The reconstruction error equals the average variance of discarded components.

### Normalized MSE (NMSE)
```
NMSE = MSE / Var(X) = (1 - CEV_k)
```

### Properties
1. **Monotonic**: MSE decreases as k increases
2. **PCA optimal**: For linear projections, PCA minimizes MSE (Eckart-Young theorem)
3. **Scale-sensitive**: Depends on data scale (use NMSE for comparison)
4. **Bias-variance tradeoff**: Higher k reduces bias but increases model complexity

### Practical Use
- **k selection**: Choose k where MSE drops below noise floor
- **Anomaly detection**: High reconstruction error → outlier
- **Compression**: Balance MSE vs. storage reduction

---

## 9. Choosing Number of Components

### Variance Threshold Method
Select minimum k such that:
```
CEV_k ≥ target_variance   (e.g., 0.95)
```

**Pros**: Objective, interpretable  
**Cons**: No statistical test, arbitrary threshold

**Implementation**:
```python
k = np.argmax(cumulative_variance >= 0.95) + 1
```

### Elbow Method
Select k at the "elbow" of scree plot.

**Pros**: Visual, intuitive  
**Cons**: Subjective, no rigorous definition

### Kaiser Criterion
Retain components with λ_k > 1 (correlation matrix only).

**Pros**: Simple rule  
**Cons**: Over-retention, limited applicability

### Broken Stick Model
Compare λ_k to expected length of k-th longest piece when unit stick is randomly broken into p pieces:

```
E[λ_k] = (1/p) · Σ_{i=k}^{p} (1/i)
```

Retain components where λ_k > E[λ_k].

### Parallel Analysis (Gold Standard)
1. Generate random datasets (same n, p, distribution)
2. Compute eigenvalues for each
3. Retain components where λ_k > λ_random_k (e.g., 95th percentile)

**Pros**: Robust, accounts for sampling variability  
**Cons**: Computationally intensive

### Cross-Validation
Optimize k using downstream task performance (e.g., regression accuracy, clustering quality).

**Pros**: Task-specific, data-driven  
**Cons**: Requires labels, computationally expensive

### Horn's Parallel Analysis Example
```
Component    Data λ    Random λ (95%)    Retain?
1              4.2          1.3           Yes
2              1.8          1.2           Yes
3              0.9          1.1            No
4              0.5          1.0            No
```

---

## 10. Whitening

### Definition
Whitening (or sphering) transforms PCA scores so that all components have unit variance:

```
Z = T · Λ^{-1/2} = X·V·Λ^{-1/2}
```

Where Λ = diag(λ₁, ..., λₚ).

### Properties
1. **Unit variance**: Var(Z_k) = 1 for all k
2. **Uncorrelated**: Cov(Z) = I (identity matrix)
3. **Isotropic**: Equal variance in all directions
4. **Scale normalization**: Removes magnitude differences

### Types of Whitening

#### ZCA Whitening (Zero-phase Component Analysis)
```
X_whitened = X·V·Λ^{-1/2}·Vᵀ
```
Preserves original data orientation; minimal distortion.

#### PCA Whitening
```
Z = T·Λ^{-1/2}  (in PC space)
```
Canonical whitening; decorrelates and normalizes variance.

### Applications
- **Neural networks**: Accelerates convergence (gradient descent)
- **ICA preprocessing**: Removes second-order correlations
- **Computer vision**: Improves feature invariance
- **Natural language**: Normalizes word embeddings

### Trade-offs
**Pros**:
- Faster optimization convergence
- Equal feature importance
- Removes scale artifacts

**Cons**:
- Loses relative variance information
- May amplify noise in low-variance components
- Reduces interpretability

### Regularized Whitening
For small eigenvalues (numerical instability):
```
Z = T · (Λ + ε·I)^{-1/2}   or   Z_k = T_k / max(√λ_k, ε)
```
Prevents division by near-zero values.

---

## 11. Relationship to SVD

### Mathematical Equivalence
For centered data matrix X (n × p):

```
X = U·Σ·Vᵀ        (SVD)
```

Where:
- U (n × n): Left singular vectors (score directions)
- Σ (n × p): Diagonal matrix of singular values σ₁ ≥ σ₂ ≥ ... ≥ σᵣ
- V (p × p): Right singular vectors (principal axes)

### PCA from SVD
```
Principal axes:    V = [v₁, v₂, ..., vₚ]      (columns of V)
Scores:            T = U·Σ = X·V
Eigenvalues:       λ_k = σ_k² / (n - 1)
Explained var:     EVR_k = σ_k² / Σ σ_i²
```

### Why SVD is Preferred
1. **Numerical stability**: Better conditioning than eigen-decomposition
2. **Efficiency**: O(min(n·p², n²·p)) vs O(p³) for large matrices
3. **Direct computation**: No need to form XᵀX (avoids precision loss)
4. **Rank deficiency**: Handles r < min(n, p) naturally

### Comparison Table
| Operation | Eigen-decomposition | SVD |
|-----------|---------------------|-----|
| Input | Covariance XᵀX | Data X |
| Complexity | O(p³) | O(n·p·min(n,p)) |
| Stability | Moderate | High |
| Rank handling | Requires rank check | Natural |
| Output | Eigenvectors/values | Singular vectors/values |

### Practical Implementation
```python
# Using SVD (recommended)
U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)
components = Vt.T           # Principal axes
scores = U * s              # PC scores
eigenvalues = s**2 / (n-1)

# Using eigen-decomposition (avoid for large p)
cov = np.cov(X_centered.T)
eigenvalues, components = np.linalg.eigh(cov)
```

---

## 12. Covariance Matrix Eigen-Decomposition

### Theoretical Foundation
For centered data X (n × p), sample covariance matrix:

```
Σ = (1/(n-1)) · Xᵀ·X
```

Eigen-decomposition:
```
Σ = V·Λ·Vᵀ
```

Where:
- V = [v₁, ..., vₚ]: Orthogonal eigenvectors (principal axes)
- Λ = diag(λ₁, ..., λₚ): Eigenvalues (variance along each axis)

### Properties of Σ
1. **Symmetric**: Σ = Σᵀ → real eigenvalues
2. **Positive semi-definite**: λ_i ≥ 0 (non-negative variance)
3. **Trace = total variance**: tr(Σ) = Σ λ_i = Σ σ²_ii
4. **Determinant = generalized variance**: det(Σ) = Π λ_i

### Algorithm Steps
1. Center data: X̃ = X - 1·μᵀ
2. Compute covariance: Σ = (X̃ᵀ·X̃)/(n-1)
3. Eigen-decomposition: Σ = VΛVᵀ
4. Sort: λ₁ ≥ λ₂ ≥ ... ≥ λₚ
5. Transform: T = X̃·V (scores)

### Numerical Considerations
- **Condition number**: κ(Σ) = λ_max/λ_min (ill-conditioned if κ >> 1)
- **Precision loss**: XᵀX can lose precision with large condition numbers
- **Scaling**: Standardize variables to avoid scale dominance
- **Regularization**: Add ε·I to Σ if singular/near-singular

### Computational Complexity
| Step | Operations |
|------|-----------|
| Centering | O(n·p) |
| Covariance (XᵀX) | O(n·p²) |
| Eigen-decomposition | O(p³) |
| **Total** | **O(n·p² + p³)** |

For n > p: Dominated by O(n·p²)  
For p > n: Use SVD instead (O(n²·p))

---

## 13. PCA Score Plots

### Definition
Score plots visualize observations in reduced PC space (typically PC1 vs PC2).

```
Score_i,k = X_i·v_k = projection of sample i onto axis k
```

### Interpretation
- **Distance from origin**: Magnitude of deviation from mean
- **Direction**: Relative contribution of each PC
- **Clustering**: Groups with similar characteristics
- **Outliers**: Points far from main cloud

### Types of Score Plots

#### 2D Score Plot (PC1 vs PC2)
```
Most common; shows maximum variance plane
```

#### 3D Score Plot (PC1, PC2, PC3)
```
Captures additional structure; use interactive visualization
```

#### Time-Series Scores
```
Plot scores vs. time to detect temporal patterns
```

#### Multi-Panel Matrix
```
Pairwise score plots for top k components
```

### Enhanced Score Plots
- **Color by group**: Different colors for known classes
- **Size by magnitude**: Point size ∝ total distance from origin
- **Confidence ellipses**: 95% confidence regions for groups
- **Convex hulls**: Visualize cluster boundaries

### Diagnostic Patterns
| Pattern | Interpretation |
|---------|----------------|
| Tight cluster | Homogeneous group |
| Spread along PC1 | High variability in primary mode |
| Outlier | Anomalous observation |
| Sub-clusters | Latent groups/classes |
| Linear trend | Time/sequence effect |
| Circular pattern | Cyclic/oscillatory behavior |

### Example Code (Python)
```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 6))
scatter = ax.scatter(scores[:, 0], scores[:, 1], 
                     c=labels, cmap='viridis', 
                     alpha=0.6, s=50)
ax.set_xlabel(f'PC1 ({evr[0]:.1%} variance)')
ax.set_ylabel(f'PC2 ({evr[1]:.1%} variance)')
ax.set_title('PCA Score Plot')
plt.colorbar(scatter, label='Class')
plt.grid(True, alpha=0.3)
```

---

## 14. Biplot Interpretation

### Definition
A biplot overlays variable loadings (arrows) on score plots, showing both observations and variables simultaneously.

### Construction
1. Plot scores (observations) in PC space
2. Add loading vectors as arrows from origin
3. Scale loadings appropriately (typically √λ scaling)

### Biplot Scaling (Gower Scaling)
For PC score matrix T (n × k) and loadings V (p × k):

```
Symmetric scaling:
  T_scaled = T·Λ^{1/2}
  V_scaled = V·Λ^{1/2}
```

Ensures:
- Distance between points ≈ inter-observation dissimilarity
- Angle between arrows ≈ correlation between variables
- Arrow length ≈ variable contribution to PCs

### Interpretation Rules

#### Arrow Direction
- **Arrow points**: Direction of increasing variable values
- **Arrow length**: Relative importance (longer = more contribution)
- **Angle between arrows**: Correlation between variables
  - Acute (< 90°): Positive correlation
  - Right (90°): No correlation  
  - Obtuse (> 90°): Negative correlation

#### Point-Arrow Relationships
- **Point position along arrow**: Approximate variable value
  - Points in arrow direction → high values
  - Points opposite arrow → low values
  - Points perpendicular → average values

#### Variable-Variable Relationships
- **Collinear arrows**: Highly correlated variables
- **Perpendicular arrows**: Uncorrelated variables
- **Opposite arrows**: Strong negative correlation

### Biplot Example Interpretation
```
           ↑ Var2 (strong positive loading on PC1)
           |
    High   |     ● ● ●
   Var2 →  ● ● ●     ● ● ●
Values    |     ● ● ●
           |
-----------+------------→ PC1 (50% variance)
           |
    Low    |     ● ● ●
   Var2 →  ● ● ●     ● ● ●
Values    |     ● ● ●
           ↓
         ← Var1 →
   (negative loading on PC1)
```
Interpretation:
- Var1 and Var2 negatively correlated (obtuse angle)
- Right-side points have high Var1, low Var2
- Top points have high Var2 across Var1 levels

### Biplot Variations
- **Distance biplot**: Focus on sample relationships (expand scores)
- **Correlation biplot**: Focus on variable relationships (expand loadings)
- **Alpha biplot**: Continuum between distance and correlation (α parameter)

---

## 15. Feature Loadings

### Definition
Loadings are the correlation between original variables and principal components:

```
Loading_{j,k} = Corr(X_j, PC_k) = v_{j,k}  (for standardized data)
```

Where v_{j,k} is the (j,k)-th element of the eigenvector matrix.

### Loading Matrix
```
L = V = [v_{j,k}]  (p × p matrix)
```

Properties:
- Each column sums of squares = 1 (unit eigenvectors)
- Each row sums of squares ≤ 1 (communality)
- Absolute values ≤ 1 (correlations)

### Interpretation Guidelines
| Loading Magnitude | Interpretation |
|-------------------|----------------|
| |loading| > 0.7 | Strong contribution |
| 0.5 – 0.7 | Moderate contribution |
| 0.3 – 0.5 | Weak contribution |
| |loading| < 0.3 | Negligible contribution |

### Communality
```
h²_j = Σ_{k=1}^{p} v_{j,k}² = Σ_{k=1}^{p} (Loading_{j,k})²
```

Proportion of variable j's variance explained by ALL components (always = 1.0 for full PCA).

For truncated PCA (k < p):
```
h²_j(k) = Σ_{m=1}^{k} v_{j,m}²  (partial communality)
```

### Pattern Interpretation

#### Single Loading High
Variable dominated by one component → easy interpretation

#### Multiple Loadings High
Variable contributes to multiple aspects → complex interpretation

#### All Loadings Low
Variable has little systematic variance (possibly noise)

### Rotation of Loadings
After rotation (e.g., Varimax), loadings become more interpretable:
- **Simple structure**: Each variable loads highly on one component only
- **Better interpretability**: Clearer factor-variable relationships
- **Variance redistribution**: Explained variance more evenly distributed

### Loading Heatmap
Visualize full loading matrix:
```python
import seaborn as sns

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(loadings, 
            annot=True, fmt='.2f',
            cmap='RdBu_r', center=0,
            xticklabels=[f'PC{i+1}' for i in range(k)],
            yticklabels=feature_names)
ax.set_title('Feature Loadings Matrix')
```

---

## 16. Dimensionality Reduction Evaluation Metrics

### 16.1 Reconstruction-Based Metrics

#### Mean Squared Error (MSE)
```python
mse = np.mean((X - X_reconstructed)**2)
```
- Lower is better
- Scale-dependent
- Sensitive to outliers

#### Normalized MSE (NMSE)
```python
nmse = mse / np.var(X)
```
- Scale-invariant
- Range: [0, ∞), lower is better
- NMSE = 0: Perfect reconstruction

#### Relative Reconstruction Error (RRE)
```python
rre = np.linalg.norm(X - X̂, 'fro') / np.linalg.norm(X, 'fro')
```
- Range: [0, 1]
- RRE = √(1 - CEV_k)
- Intuitive: fraction of information lost

### 16.2 Information Preservation Metrics

#### Explained Variance Ratio (EVR)
```python
evr = eigenvalues / eigenvalues.sum()
```
- Range: [0, 1]
- Higher is better
- Direct PCA output

#### Cumulative Variance (CEV)
```python
cev = np.cumsum(evr)
```
- Monotonic increasing
- Target typically 0.8–0.95
- Trade-off: accuracy vs. dimensionality

#### Information Fidelity Criterion (IFC)
```python
ifc = 1 - (p - k)/p * (1 - cev_k)  # Heuristic
```
- Balances reduction vs. preservation
- Higher = better trade-off

### 16.3 Downstream Task Metrics

#### Classification Accuracy
```python
# Use PCA-reduced features for classifier
accuracy_pca = clf.score(X_test_pca, y_test)
```
Compare to accuracy with original features:
- Accuracy_pca ≈ Accuracy_original: Good reduction
- Accuracy_pca << Accuracy_original: Too aggressive

#### Clustering Quality
**Silhouette Score**:
```python
silhouette = silhouette_score(X_reduced, labels)
```
- Range: [-1, 1], higher is better
- Assess cluster separation in reduced space

**Davies-Bouldin Index**:
```python
db = davies_bouldin_score(X_reduced, labels)
```
- Lower is better
- Compactness vs. separation

#### Regression Performance
```python
r2_pca = r2_score(y_test, model.predict(X_test_pca))
rmse_pca = np.sqrt(mse(y_test, model.predict(X_test_pca)))
```
Compare R² and RMSE to baseline.

### 16.4 Intrinsic Dimensionality Metrics

#### Participation Ratio (PR)
```python
pr = (Σ λ_i)² / Σ λ_i²
```
- Estimates effective dimensionality
- Range: [1, p]
- Higher → more uniform variance distribution

#### Scree Test Metrics
**Variance of eigenvalues**:
```python
eigvar = np.var(eigenvalues)
```
- High variance → clear dominant components
- Low variance → no clear structure

### 16.5 Geometric Preservation Metrics

#### Trustworthiness (Local Structure)
```python
from sklearn.manifold import trustworthiness
trust = trustworthiness(X, X_reduced, n_neighbors=12)
```
- Range: [0, 1], higher is better
- Measures preservation of local neighborhoods
- Important for visualization applications

#### Continuity (Global Structure)
```python
from sklearn.manifold import continuity
cont = continuity(X, X_reduced, n_neighbors=12)
```
- Range: [0, 1], higher is better
- Measures preservation of global relationships

### 16.6 Computational Efficiency Metrics

#### Compression Ratio
```python
compression = (n * p) / (n * k + k * p)  # Storage reduction
```
- Higher = better compression
- Consider reconstruction overhead

#### Speedup
```python
speedup = time_original / time_pca
```
- Training/inference time reduction
- Include PCA overhead in measurement

### 16.7 Stability Metrics

#### Bootstrap Stability
```python
# Resample data, recompute PCA, compare loadings
stability = np.mean([cosine_similarity(V_boot, V_orig) 
                      for _ in range(n_boot)])
```
- Range: [0, 1], higher is more stable
- Important for small sample sizes

#### Cross-Validation Variance
```python
cv_var = np.var([cev_k for fold in cv_folds])
```
- Lower = more stable across data splits
- High variance → unreliable component choice

### 16.8 Selection Criteria Summary

| Criterion | Best For | Formula | Optimization |
|-----------|----------|---------|--------------|
| **MSE** | Reconstruction accuracy | (1/np)‖X-X̂‖² | Minimize |
| **CEV** | Variance retention | Σλ_i/Σλ | Target threshold |
| **Silhouette** | Clustering | (b-a)/max(a,b) | Maximize |
| **Trustworthiness** | Visualization | Local neighbor preservation | Maximize |
| **BIC/AIC** | Model selection | -2logL + pen(k) | Minimize |
| **Elbow** | Visual inspection | Scree plot | Subjective |

### 16.9 Comprehensive Evaluation Workflow

```python
def evaluate_pca(X, k_range=range(1, min(20, X.shape[1]))):
    results = []
    
    for k in k_range:
        # Fit PCA
        pca = PCA(n_components=k)
        X_red = pca.fit_transform(X)
        X_rec = pca.inverse_transform(X_red)
        
        # Reconstruction metrics
        mse = np.mean((X - X_rec)**2)
        nmse = mse / np.var(X)
        cev = pca.explained_variance_ratio_.sum()
        
        # Downstream task (example: classification)
        clf = LogisticRegression()
        scores = cross_val_score(clf, X_red, y, cv=5)
        
        # Geometric preservation
        trust = trustworthiness(X, X_red, n_neighbors=12)
        
        results.append({
            'k': k,
            'MSE': mse,
            'NMSE': nmse,
            'CEV': cev,
            'Clf_Accuracy': scores.mean(),
            'Trustworthiness': trust
        })
    
    return pd.DataFrame(results)
```

### 16.10 Trade-off Analysis

**Pareto Frontier**: Identify k providing best balance:
- Plot CEV vs. k (diminishing returns)
- Plot downstream accuracy vs. k (saturation)
- Plot computation time vs. k (efficiency)

**Knee Point Detection**: Use Kneedle algorithm or curvature analysis to find optimal k.

### 16.11 Domain-Specific Considerations

| Domain | Key Metrics | Typical Targets |
|--------|-------------|----------------|
| Image compression | PSNR, SSIM | PSNR > 30 dB, SSIM > 0.9 |
| Genomics | CEV, stability | CEV > 0.8, high bootstrap stability |
| Finance | Downstream return | Risk-adjusted performance |
| NLP | Semantic coherence | Task-specific evaluation |
| Anomaly detection | Reconstruction error | Low false positive rate |

---

## References

1. Jolliffe, I. T. (2002). *Principal Component Analysis* (2nd ed.). Springer.
2. Abdi, H., & Williams, L. J. (2010). Principal component analysis. *Wiley Interdisciplinary Reviews: Computational Statistics*, 2(4), 433-459.
3. Jackson, J. E. (1991). *A User's Guide to Principal Components*. Wiley.
4. Pearson, K. (1901). On lines and planes of closest fit to systems of points in space. *Philosophical Magazine*, 2(11), 559-572.
5. Hotelling, H. (1933). Analysis of a complex of statistical variables into principal components. *Journal of Educational Psychology*, 24(6), 417-441.
6. Gower, J. C., & Hand, D. J. (1996). *Biplots*. CRC Press.
7. Cangelosi, R., & Goriely, A. (2007). Component retention in principal component analysis with application to cDNA microarray data. *Biology Direct*, 2(1), 2.
8. Peres-Neto, P. R., et al. (2003). Assessing the robustness of biological interpretations of PCA results. *Ecology*, 84(9), 2347-2363.

---

*Document version: 1.0 | Created: 2026-04-24 | PCA Metrics & Evaluation Comprehensive Reference*