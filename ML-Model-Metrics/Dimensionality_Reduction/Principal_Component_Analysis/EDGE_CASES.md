# Principal Component Analysis (PCA) – Edge Cases & Limitations

## Overview
PCA is a powerful but nuanced technique. This document catalogs edge cases, limitations, and critical considerations when applying PCA in practice.

---

## 1. Scaling Necessity (Standardization)

### The Problem
PCA is sensitive to the scale of input variables. Variables with larger magnitudes dominate the principal components, regardless of their actual importance.

### Covariance vs. Correlation Matrix

#### Covariance Matrix PCA (Raw Data)
`
Σ_cov = (1/(n-1)) · X̃ᵀX̃
`
- Variables in original units
- High-variance features dominate PCs  
- Biased toward features with large numerical ranges

#### Correlation Matrix PCA (Standardized Data)
`
X_std = (X - μ) / σ
Σ_corr = (1/(n-1)) · X_stdᵀX_std
`
- All variables have variance = 1
- Equal footing for all features
- Recommended for mixed-scale data

### When to Standardize
| Data Type | Standardize? | Rationale |
|-----------|-------------|-----------|
| Same units (e.g., all pixels) | Optional | Natural scale equal |
| Mixed units (e.g., kg, cm, $) | **Yes** | Prevent scale dominance |
| Percentages/proportions | Optional | Already normalized |
| Binary variables | **Yes** | Mean=0, std≈1 |

### Implementation
`python
from sklearn.preprocessing import StandardScaler
X_scaled = StandardScaler().fit_transform(X)
pca.fit(X_scaled)
`

---

## 2. PCA Sensitive to Outliers

### Why PCA is Sensitive
PCA optimizes variance, and outliers disproportionately increase variance:

`
Variance = (1/(n-1)) · Σ(x_i - μ)²
`

Single outlier → large deviation → inflated variance → distorted principal axes

### Impact
- Shifts mean: μ = (1/n) · Σ x_i
- Inflates covariance: Σ ∝ Σ (x_i - μ)(x_i - μ)ᵀ
- Rotates PCs toward outlier direction

### Outlier Detection Using PCA

#### Reconstruction Error
`python
recon_error = ||x - X̂||²
`
High error → potential outlier

#### Mahalanobis Distance
`python
D² = Σ (t_k² / λ_k)  for k=1..m
`

### Robust PCA Alternatives
1. **Robust covariance** (MinCovDet)
2. **L1-PCA** (median-based)
3. **RPCA**: X = L + S (low-rank + sparse)
4. **Trimming**: Remove outliers before PCA

### Mitigation
- Pre-screening for outliers
- Winsorization (cap extremes)
- Robust scaling (median/IQR)
- Use t-SNE/UMAP instead

---

## 3. Linear Method Only

### Fundamental Limitation
PCA finds **linear** subspaces. Non-linear structures poorly captured.

### Example: Swiss Roll
3D manifold that is intrinsically 2D but curved. PCA sees 3D spread, not 2D sheet.

### Kernel PCA: Non-linear Extension
Maps data to higher-dimensional space where linear:
`
φ: X → F (feature space)
K(x,y) = ⟨φ(x), φ(y)⟩_F
`

### Common Kernels
- **Linear**: xᵀy
- **RBF**: exp(-γ‖x-y‖²)
- **Polynomial**: (xᵀy + c)ᵈ
- **Sigmoid**: tanh(κxᵀy + c)

### Alternative Non-linear Methods
- **t-SNE**: Local structure, visualization only
- **UMAP**: Local + global, faster
- **Isomap**: Geodesic distances
- **Autoencoders**: Neural network compression

### Decision Guide
**Use PCA when:**
- Linear relationships
- Interpretability matters  
- Efficiency needed

**Use non-linear when:**
- Clear non-linear structure
- Visualization primary goal
- Linear PCA <50% variance

### Testing Linearity
- Scree plot: sharp elbow = linear
- Residuals: structure = non-linearity
- Correlation: low pairwise may hide non-linear deps

---

## 4. Interpretation of Principal Components

### What Are PCs?
Linear combinations:
`
PC_k = v_{k1}·X_1 + ... + v_{kp}·X_p
`

### Interpretation Challenges

1. **Mixed units/signs**: Hard to interpret combinations
2. **Dense loadings**: Many features → no clear theme
3. **Orthogonality**: Natural groups may be correlated
4. **Variance ≠ importance**: High-var PCs may be noise

### Strategies

#### Examine Loadings
`python
for i, feat in enumerate(features):
    print(f'{feat}: {loadings[i, :3]}')
`
Look for |loading| > 0.5, consistent signs

#### Varimax Rotation
Rotates PCs to simple structure:
- Each variable loads on one component
- Clearer interpretation
- Loses orthogonality, slight variance redistribution

#### Focus on Top Contributors
`python
top = np.argsort(np.abs(loadings[:, k]))[-5:][::-1]
`

#### Relabel Based on Content
- PC1 → Socioeconomic Status
- PC2 → Health Status

#### Correlation with Outcomes
`python
corr = np.corrcoef(scores[:, i], outcome)[0, 1]
`
Helps assign meaning

#### Biplots
Show variables and observations together

### Domain Examples
- **Genetics**: PC1 = immune pathway (genes up/down together)
- **Finance**: PC1 = market mode (all stocks together)
- **Psychology**: PC1 = extraversion factor

### Pitfalls
- Over-interpreting small loadings (|loading| < 0.3)
- Ignoring sign (negative = inverse relationship)
- Forcing interpretations
- Cherry-picking

---

## 5. Choosing Number of Components

### The Trade-off
**Too few**: Lose information, high error, poor performance  
**Too many**: Include noise, overfitting, inefficiency

### Methods Compared

| Method | Pros | Cons | Best For |
|--------|------|------|----------|
| Variance threshold | Simple, objective | Arbitrary threshold | General purpose |
| Elbow method | Visual, intuitive | Subjective | Exploration |
| Kaiser (λ>1) | Simple rule | Over-retention | Correlation only |
| Broken stick | Statistical | Conservative | Ecology |
| Parallel analysis | Robust, accounts sampling | Computationally heavy | Research |
| Cross-validation | Task-optimal | Needs labels, expensive | Prediction |
| Scree test | Classic | Subjective | Teaching |

### 1. Variance Threshold (Most Common)
`python
target = 0.95
cumulative = np.cumsum(explained_variance_ratio)
k = np.argmax(cumulative >= target) + 1
`

**Targets:**
- 70-80%: Exploration
- 85-90%: General ML
- 95%: High-fidelity
- 99%: Near-lossless

### 2. Elbow Method (Visual)
`python
plt.plot(range(1, p+1), eigenvalues, 'bo-')
`
Automated: Kneedle algorithm

### 3. Kaiser Criterion (λ > 1)
`python
k = np.sum(eigenvalues > 1)  # Standardized only
`

**Problems:**
- Over-retention (keeps too many)
- Invalid for covariance matrices
- Ignores sampling variability

**When valid:**
- Standardized data
- Large samples (n > 500)
- Field convention

### 4. Broken Stick Model
Compare eigenvalues to random stick broken into p pieces:

`
E[λ_k] = (1/p) · Σ_{i=k}^{p} (1/i)
`

Retain: λ_k > E[λ_k]

Conservative, fewer than Kaiser

### 5. Parallel Analysis (Gold Standard)
Compare to eigenvalues from random data:

`python
# Generate B random datasets (same n, p)
# Compute eigenvalues for each
# Retain: λ_actual > λ_random(95th percentile)
`

**Advantages:**
- Accounts for sampling variability
- Controls false retention
- Data-adaptive

**Accuracy (simulation):**
- Parallel Analysis: 78%
- Kaiser: 45%
- Variance: 52%
- Scree: 38%

### 6. Cross-Validation (Task-Specific)
Optimize k for downstream performance:

`python
for k in k_range:
    pipeline = Pipeline([
        ('pca', PCA(n_components=k)),
        ('clf', LogisticRegression())
    ])
    scores = cross_val_score(pipeline, X, y, cv=5)
`

Best for predictive modeling with labels

### Decision Tree

`
Goal → Method
│
├─ Visualization? → 2-3 components (try t-SNE/UMAP)
│
├─ Feature extraction + labels? → Cross-validation
│
└─ Feature extraction no labels?
   ├─ Want statistical rigor? → Parallel analysis
   └─ Want simplicity? → Variance threshold (85-95%)
`

---

## 6. Curse of Dimensionality Benefits

### How PCA Helps
- Reduces p → mitigates distance concentration
- Improves density estimation
- Reduces overfitting risk
- Faster computation

### Example
n=100 samples, p=1000 features  
Volume grows exponentially: need n ~ 10^p for uniform coverage  
PCA to k=10: manageable, better density

---

## 7. Overfitting Reduction via PCA

### Mechanism
- Removes low-variance components (often noise)
- Reduces model complexity
- Improves generalization

### Trade-off
Too aggressive → underfitting  
Too lenient → overfitting

Validate: compare train/test performance vs. k

---

## 8. PCA for Visualization Limitations

### Problems
- Loses structure if variance ≠ key signal
- 2D/3D may miss important higher-D structure
- Clusters may overlap in projection
- Distances not preserved globally

### Solution
- Use t-SNE/UMAP for visualization
- Keep PCA for feature extraction
- Validate with multiple methods

---

## 9. When PCA Fails (Non-linear Manifolds)

### Examples
- Swiss roll
- Circular clusters
- Hierarchical structure
- Periodic patterns

### Detection
- Low variance explained by many PCs
- Structure in residuals
- Poor reconstruction error

### Alternatives
- Kernel PCA
- t-SNE / UMAP (visualization)
- Isomap (geodesic)
- Autoencoders

---

## 10. Batch PCA vs. Incremental PCA

### Batch PCA
`python
pca = PCA(n_components=k)
pca.fit(X)  # X in memory
`

**Pros:**
- Exact solution
- Fast for moderate data

**Cons:**
- Needs all data in memory
- O(n·p² + p³) time
- Not online

### Incremental PCA
`python
from sklearn.decomposition import IncrementalPCA
ipca = IncrementalPCA(n_components=k)
for batch in data_generator:
    ipca.partial_fit(batch)
`

**Pros:**
- Memory efficient (batch size << n)
- Online/streaming
- Handles large datasets

**Cons:**
- Approximate (slight numerical difference)
- Slower per sample
- Batch order can matter

### When to Use Incremental
- Dataset > RAM
- Streaming data
- Large n, moderate p
- Online learning

---

## 11. Random SVD for Large p

### Standard SVD
O(n·p·min(n,p)) – expensive for large p

### Randomized SVD
Approximates top k singular vectors in O(n·p·log(k))

`python
from sklearn.decomposition import PCA
pca = PCA(n_components=k, svd_solver='randomized')
pca.fit(X)
`

**When to use:**
- Very large p (e.g., text, images)
- Only top k components needed
- Approximate solution acceptable

---

## 12. Reconstruction Error vs. Variance

### Key Insight
`
MSE ∝ 1 - CEV
`

Reconstruction error minimized ⇔ variance maximized  
(Eckart-Young theorem)

### Choosing k
- Low MSE: High k (near-lossless)
- High CEV: Moderate k (e.g., 95%)
- Task performance: CV-optimized k

**Balance:** Information retention vs. model complexity

---

## Summary Checklist

Always scale mixed-unit data  
Check for outliers (robust if present)  
Visualize (scree, scores, biplots)  
Test linearity assumption  
Use parallel analysis for rigor  
Interpret loadings for meaning  
Validate k choice (CEV, CV, or task)  
Consider alternatives if non-linear  
Use incremental/randomized for big data  
Balance variance vs. complexity  

---

## References

1. Jolliffe, I. T. (2002). Principal Component Analysis (2nd ed.).  
2. Abdi & Williams (2010). Principal component analysis. WIREs Comp Stat.  
3. Peres-Neto et al. (2003). Assessing robustness of PCA results. Ecology.  
4. Hayton et al. (2004). A review of components retention. Org Res Methods.  
5. Kaiser (1960). The application of electronic computers to factor analysis.  
6. Horn (1965). A rationale for parallel analysis. Psychometrika.  
7. Candes et al. (2011). Robust PCA: Exact recovery via convex optimization.  

---

*Document version: 1.0 | Created: 2026-04-24 | PCA Edge Cases & Limitations Reference*