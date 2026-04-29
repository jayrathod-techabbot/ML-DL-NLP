# Hierarchical Clustering (Agglomerative) - Metrics & Evaluation

## Table of Contents
- [Linkage Criteria](#linkage-criteria)
- [Dendrogram Interpretation](#dendrogram-interpretation)
- [Cophenetic Correlation Coefficient](#cophenetic-correlation-coefficient)
- [Inconsistency Coefficient](#inconsistency-coefficient)
- [Truncation for k Clusters](#truncation-for-k-clusters)
- [Evaluation Metrics](#evaluation-metrics)
- [Distance Metric Choice](#distance-metric-choice)
- [Cluster Stability via Bootstrapping](#cluster-stability-via-bootstrapping)
- [Comparison to K-Means Metrics](#comparison-to-k-means-metrics)

---

## Linkage Criteria

Linkage criteria determine how the distance between clusters is computed during the agglomerative merging process.

### Single Linkage (Nearest Neighbor)

**Definition**: Distance between two clusters is the minimum distance between any two points from each cluster.

```
d(C_i, C_j) = min_{x∈C_i, y∈C_j} d(x, y)
```

**Properties**:
- Sensitive to noise and outliers
- Produces long, chaining clusters
- Can handle non-elliptical shapes
- Tends to merge clusters at low height

**Use case**: When clusters are non-compact or intertwined; discovering cascading/chain-like structures.

### Complete Linkage (Farthest Neighbor)

**Definition**: Distance between two clusters is the maximum distance between any two points from each cluster.

```
d(C_i, C_j) = max_{x∈C_i, y∈C_j} d(x, y)
```

**Properties**:
- Produces compact, spherical clusters
- Sensitive to outliers (one far point dictates cluster distance)
- Robust to chaining effect
- Tends to break large clusters

**Use case**: When compact, well-separated clusters are desired; outlier-sensitive applications.

### Average Linkage (UPGMA - Unweighted Pair Group Method with Arithmetic Mean)

**Definition**: Distance between two clusters is the average of all pairwise distances between points in the two clusters.

```
d(C_i, C_j) = (1 / (|C_i| × |C_j|)) × Σ_{x∈C_i} Σ_{y∈C_j} d(x, y)
```

**Properties**:
- Compromise between single and complete linkage
- Less sensitive to outliers than complete linkage
- More robust than single linkage
- Produces moderate-shaped clusters

**Use case**: General-purpose clustering when neither chaining nor outlier sensitivity is acceptable.

### Ward's Method (Minimum Variance)

**Definition**: Merges clusters to minimize the increase in total within-cluster variance (ESS - Error Sum of Squares).

```
d(C_i, C_j) = (|C_i| × |C_j|) / (|C_i| + |C_j|) × || centroid(C_i) - centroid(C_j) ||²
```

Equivalently, the increase in inertia after merging:
```
Δ(C_i ∪ C_j) = Σ_{x∈C_i∪C_j} ||x - centroid(C_i∪C_j)||² - Σ_{x∈C_i} ||x - centroid(C_i)||² - Σ_{x∈C_j} ||x - centroid(C_j)||²
```

**Properties**:
- Produces compact, spherical clusters similar to K-means
- Minimizes variance within clusters
- Sensitive to cluster size differences
- **Requires Euclidean distance** (mathematically derived from squared Euclidean)

**Use case**: When compact, spherical clusters are desired; similar objectives to K-means but with hierarchical structure.

### Lance-Williams Formula

All linkage criteria can be expressed via the Lance-Williams recursive formula:

```
d(C_k, C_i∪C_j) = α_i × d(C_k, C_i) + α_j × d(C_k, C_j) + β × d(C_i, C_j) + γ × |d(C_k, C_i) - d(C_k, C_j)|
```

Parameters for each method:

| Linkage | α_i | α_j | β | γ |
|---------|-----|-----|---|-----|
| Single | 0.5 | 0.5 | 0 | -0.5 |
| Complete | 0.5 | 0.5 | 0 | 0.5 |
| Average | \|C_i\|/( \|C_i\|+\|C_j\| ) | \|C_j\|/( \|C_i\|+\|C_j\| ) | 0 | 0 |
| Ward | ( \|C_i\|+\|C_k\| )/( \|C_i\|+\|C_j\|+\|C_k\| ) | ( \|C_j\|+\|C_k\| )/( \|C_i\|+\|C_j\|+\|C_k\| ) | - \|C_k\|/( \|C_i\|+\|C_j\|+\|C_k\| ) | 0 |

---

## Dendrogram Interpretation

A dendrogram is a tree diagram that records the sequences of merges or splits.

### Structure

```
Height
  ^
  |                    +-------+
  |                   /         \
  |              +---+           +---+
  |             /                    \
  |        +---+                      +---+
  |       /                                \
  |   +--+                                    +--+
  |  /                                            \
  +--+----+----+----+----+----+----+----+----+----+-----> Objects
     1    2    3    4    5    6    7    8    9    10
```

### Reading a Dendrogram

1. **Leaves**: Individual data points or starting clusters at the bottom
2. **Branches**: Merge operations; the vertical line indicates the distance/height at which merging occurred
3. **Height (y-axis)**: The distance or dissimilarity at which two clusters merged
4. **Horizontal lines**: Connect merged clusters

### Key Interpretations

- **Merge height**: The distance threshold at which two subclusters were combined
- **Cluster composition**: Trace from leaf to root to see which points belong together
- **Cluster separation**: Distance between two clusters = height where their branches join
- **Tree balance**: Balanced trees suggest homogeneous cluster sizes; unbalanced suggest hierarchy of cluster importance

### Determining Optimal k from Dendrogram

1. **Visual elbow method**: Look for largest vertical gap (height jump) in the dendrogram
2. **Cut at height h**: Draw horizontal line at height h → number of intersecting vertical lines = number of clusters
3. **Cut for k clusters**: Count from bottom, find height where exactly k vertical lines remain

```
Example: Cutting dendrogram for k=3
  ^
  |         +-----+      +-----+
  |        /       \    /       \
  |   +---+         +--+         +---+
  |  /                                     \
  +--+----+----+----+----+----+----+----+----+--->
      A    B    C    D    E    F    G    H    I

Cut line (horizontal) at height → intersects 3 vertical lines → k=3 clusters
```

---

## Cophenetic Correlation Coefficient

The cophenetic correlation coefficient (CPCC) measures how faithfully the dendrogram preserves the original pairwise distances.

### Definition

```
CPCC = correlation(U, V)
```

Where:
- `U` = vector of original pairwise distances between all points
- `V` = vector of cophenetic distances (height at which two points are first merged in dendrogram)

### Cophenetic Distance

The cophenetic distance between two observations is the height in the dendrogram where they are first clustered together.

```
For points x_i and x_j:
  cophenetic_distance(i, j) = height of the node where clusters containing i and j merge
```

### Calculation

```python
from scipy.cluster.hierarchy import cophenet
from scipy.spatial.distance import pdist

# Z = linkage matrix from hierarchical clustering
# X = original data
coph_corr, coph_dists = cophenet(Z, pdist(X))
# coph_corr ∈ [-1, 1], closer to 1 = better preservation of distances
```

### Interpretation

| CPCC Value | Interpretation |
|------------|----------------|
| 0.90 - 1.00 | Excellent preservation of pairwise distances |
| 0.75 - 0.90 | Good preservation |
| 0.50 - 0.75 | Moderate preservation |
| < 0.50 | Poor preservation, dendrogram doesn't reflect original distances well |

### Properties

- **Range**: [-1, 1], but typically positive for reasonable clusterings
- **High CPCC**: Dendrogram accurately represents original dissimilarities
- **Low CPCC**: Suggests the clustering doesn't respect original distances; consider different linkage/distance
- **Linkage comparison**: Ward often gives high CPCC for compact data; single linkage may give lower CPCC

---

## Inconsistency Coefficient

The inconsistency coefficient measures how much a merge deviates from the pattern of merges at similar heights.

### Definition

For a node in the dendrogram at height `h` with `k` descendant nodes in its subtree:

```
inconsistency = (h - μ) / σ
```

Where:
- `μ` = mean height of the k merges in the subtree below the node
- `σ` = standard deviation of heights in the subtree
- `k` = number of levels to consider (typically 3-5)

### Interpretation

| Inconsistency Value | Meaning |
|---------------------|---------|
| < 0.8 | Merge is consistent with subtree pattern |
| 0.8 - 2.0 | Moderately inconsistent |
| > 2.0 | Highly inconsistent; suggests natural cluster boundary |

### Usage

```python
from scipy.cluster.hierarchy import inconsistent

# R = inconsistency matrix
# R[i, 0] = mean height of merges in subtree of node i
# R[i, 1] = standard deviation
# R[i, 2] = number of original observations in subtree
# R[i, 3] = inconsistency coefficient
R = inconsistent(Z, d=3)  # d = number of levels to consider
```

### Application

- **Flat clusters from inconsistency**: Cut dendrogram where inconsistency exceeds threshold
- **Detecting natural clusters**: High inconsistency suggests a genuine cluster division
- **Unlike height-based cutting**: Considers the statistical pattern of merges, not just absolute height

---

## Truncation for k Clusters

### Cutting Dendrogram at Height h

```
clusters = f(Z, t=h, criterion='distance')
```

Horizontal cut: all merges above height `h` are reversed; clusters are formed at that level.

### Cutting for k Clusters

```
clusters = f(Z, k=k, criterion='maxclust')
```

Ensures exactly `k` clusters by finding the appropriate height.

### Relationship Between Height and k

```python
import numpy as np
from scipy.cluster.hierarchy import fcluster, leaders

def height_for_k(Z, k):
    """Find the height at which dendrogram yields k clusters."""
    # Get monotonic merge heights
    merge_heights = Z[:, 2]
    
    # Sort unique heights
    unique_heights = np.unique(merge_heights)
    
    # Binary search for height giving k clusters
    for h in unique_heights:
        labels = fcluster(Z, h, criterion='distance')
        if len(np.unique(labels)) >= k:
            return h
    return unique_heights[-1]
```

### Truncation Methods

| Method | Criterion | Description |
|--------|-----------|-------------|
| Distance cut | `criterion='distance'` | Cut at specified height |
| Max clusters | `criterion='maxclust'` | Cut to get at most k clusters |
| Inconsistency | `criterion='inconsistent'` | Cut where inconsistency exceeds threshold |
| Monocrit | `criterion='monocrit'` | Custom criterion based on node statistics |

### Practical Considerations

1. **Height-based cutting**: Natural when you have a distance threshold in mind
2. **k-based cutting**: Natural when you know the number of clusters
3. **Inconsistency-based**: Useful for finding "natural" clusters without predetermined k
4. **Warning**: Cutting for k doesn't guarantee optimal k; use with evaluation metrics

---

## Evaluation Metrics

### Silhouette Score

Measures how similar a point is to its own cluster compared to other clusters.

```
s(i) = (b(i) - a(i)) / max(a(i), b(i))
```

Where:
- `a(i)` = mean distance from point i to other points in same cluster
- `b(i)` = mean distance from point i to points in nearest other cluster

**Range**: [-1, 1]
- **+1**: Point is far from other clusters, well-matched to its own
- **0**: Point is on border between clusters
- **-1**: Point is likely assigned to wrong cluster

```python
from sklearn.metrics import silhouette_score

score = silhouette_score(X, labels)
# Average over all points: higher = better clustering
```

### Cophenetic Correlation Coefficient (Revisited as Metric)

Used as an internal evaluation metric:
- Higher CPCC = dendrogram better preserves original distances
- Compare across linkage methods to choose best linkage

```python
from scipy.cluster.hierarchy import cophenet
from scipy.spatial.distance import pdist

c, coph_dists = cophenet(Z, pdist(X))
print(f"Cophenetic Correlation: {c:.4f}")
```

### Dunn Index

Measures cluster compactness and separation.

```
Dunn = min_{i≠j} d(C_i, C_j) / max_k diameter(C_k)
```

Where:
- `d(C_i, C_j)` = inter-cluster distance (minimum distance between points in different clusters)
- `diameter(C_k)` = maximum distance between any two points in cluster k

**Higher Dunn = better** (well-separated, compact clusters)

### Davies-Bouldin Index

Average similarity between each cluster and its most similar cluster.

```
DB = (1/k) × Σ_i max_{j≠i} ( (δ_i + δ_j) / d(centroid_i, centroid_j) )
```

Where:
- `δ_i` = average distance from points to centroid of cluster i
- Lower DB = better clustering

### Calinski-Harabasz Index (Variance Ratio)

Ratio of between-cluster dispersion to within-cluster dispersion.

```
CH = (trace(B) / (k-1)) / (trace(W) / (n-k))
```

Where B = between-cluster scatter matrix, W = within-cluster scatter matrix.
**Higher CH = better** (well-separated clusters).

### Comparison of Metrics

| Metric | Range | Higher/Lower | Needs Ground Truth |
|--------|-------|--------------|-------------------|
| Silhouette | [-1, 1] | Higher better | No |
| Cophenetic Correlation | [-1, 1] | Higher better | No |
| Dunn Index | [0, ∞) | Higher better | No |
| Davies-Bouldin | [0, ∞) | Lower better | No |
| Calinski-Harabasz | [0, ∞) | Higher better | No |
| Adjusted Rand Index | [-1, 1] | Higher better | Yes |
| Normalized Mutual Info | [0, 1] | Higher better | Yes |

---

## Distance Metric Choice

### Common Distance Metrics

| Metric | Formula | Properties | Use Case |
|--------|---------|------------|----------|
| Euclidean | √(Σ (x_i - y_i)²) | Standard, isotropic | General-purpose, Ward linkage |
| Manhattan | Σ \|x_i - y_i\| | Robust to outliers | High-dimensional data, grid-like |
| Minkowski | (Σ \|x_i - y_i\|^p)^(1/p) | Generalization | p=1 Manhattan, p=2 Euclidean |
| Cosine | 1 - (x·y)/(‖x‖‖y‖) | Orientation-based | Text, high-dim, direction matters |
| Mahalanobis | √( (x-y)^T S^(-1) (x-y) ) | Accounts for correlation | When features correlated |
| Correlation | 1 - \|corr(x,y)\| | Similarity in patterns | Time series, gene expression |
| Hamming | count(x_i ≠ y_i) | Binary/categorical | Categorical data |
| Jaccard | 1 - \|intersection\|/\|union\| | Set similarity | Set data, binary vectors |

### Linkage-Distance Compatibility

| Linkage | Recommended Distance | Notes |
|---------|---------------------|-------|
| Ward | **Euclidean only** | Derived mathematically from squared Euclidean |
| Single | Any metric | Specifically good with Manhattan for chaining |
| Complete | Any metric | Euclidean or Manhattan typical |
| Average | Any metric | Robust to metric choice |

### Why Ward Requires Euclidean

Ward's method minimizes within-cluster variance:

```
Ward merge criterion = (|C_i|·|C_j|)/(|C_i|+|C_j|) × ||μ_i - μ_j||²
```

This is mathematically equivalent to squared Euclidean distance between centroids, weighted by cluster sizes. Using non-Euclidean distances with Ward is **incorrect** and may produce meaningless results.

### Distance Metric Selection Guidelines

1. **Data scale matters**: Standardize features before clustering
2. **Euclidean**: Default choice; spherical clusters, isotropic variance
3. **Manhattan**: High-dimensional data, outliers present, grid-like movement
4. **Cosine**: Text data, document clustering, when magnitude doesn't matter
5. **Correlation**: Time series, gene expression (pattern similarity)
6. **Mahalanobis**: When features have different scales and correlations

### Effect on Dendrogram

```python
# Compare distance metrics with same linkage
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, dendrogram

for metric in ['euclidean', 'cityblock', 'cosine']:
    Z = linkage(X, method='average', metric=metric)
    # Different distance → different dendrogram structure
```

---

## Cluster Stability via Bootstrapping

Since hierarchical clustering is deterministic, stability is assessed by resampling rather than multiple runs.

### Bootstrap Procedure

1. **Resample with replacement**: Create B bootstrap samples from the original data
2. **Cluster each sample**: Run hierarchical clustering on each bootstrap sample
3. **Compare cluster assignments**: Measure similarity between original and bootstrap clusters

### Stability Metrics

#### Bootstrap Proportion (BP)

For each cluster in the original clustering, compute the proportion of bootstrap samples where the same cluster (or similar) appears.

```python
import numpy as np
from scipy.cluster.hierarchy import fcluster

def bootstrap_stability(X, n_bootstrap=100, linkage='ward', k=3):
    """
    Estimate cluster stability via bootstrapping.
    Returns stability scores for each cluster.
    """
    n = X.shape[0]
    
    # Original clustering
    from scipy.cluster.hierarchy import linkage
    Z_orig = linkage(X, method=linkage)
    labels_orig = fcluster(Z_orig, k, criterion='maxclust')
    
    stability_scores = np.zeros(k)
    counts = np.zeros(k)
    
    for b in range(n_bootstrap):
        # Bootstrap sample
        idx = np.random.choice(n, size=n, replace=True)
        X_boot = X[idx]
        
        # Cluster bootstrap sample
        Z_boot = linkage(X_boot, method=linkage)
        labels_boot = fcluster(Z_boot, k, criterion='maxclust')
        
        # Map bootstrap labels back to original indices
        # (This is simplified; proper implementation uses subtree matching)
        # ...
    
    return stability_scores
```

#### Clusterwise Stability via Jaccard Index

For each pair of points, compute the proportion of bootstrap samples where they are clustered together.

```python
def pairwise_stability(X, n_bootstrap=100, linkage='ward'):
    """Compute bootstrap stability matrix."""
    n = X.shape[0]
    co_occurrence = np.zeros((n, n))
    
    for b in range(n_bootstrap):
        idx = np.random.choice(n, size=n, replace=True)
        X_boot = X[idx]
        Z = linkage(X_boot, method=linkage)
        labels = fcluster(Z, t=0.5, criterion='distance')
        
        # Count co-occurrences
        for i in range(n):
            for j in range(i+1, n):
                if labels[i] == labels[j]:
                    co_occurrence[i, j] += 1
                    co_occurrence[j, i] += 1
    
    return co_occurrence / n_bootstrap
```

### Interpretation

| Stability Score | Interpretation |
|-----------------|----------------|
| 0.90 - 1.00 | Highly stable cluster |
| 0.70 - 0.90 | Moderately stable |
| 0.50 - 0.70 | Unstable, consider different parameters |
| < 0.50 | Very unstable, cluster may be artifact |

### Factors Affecting Stability

1. **Sample size**: Small samples → unstable clusters
2. **Linkage method**: Ward typically most stable for compact data
3. **Distance metric**: Appropriate metric → better stability
4. **Number of features**: High-dimensional data → less stable
5. **Outliers**: Outliers reduce stability

---

## Comparison to K-Means Metrics

### Key Differences

| Aspect | Hierarchical Clustering | K-Means |
|--------|------------------------|---------|
| **Deterministic** | Yes (same input → same output) | No (random initialization) |
| **Distance metric** | Flexible (any metric) | Limited to Euclidean (or variants) |
| **Cluster shape** | Varies by linkage | Spherical only |
| **Hierarchy** | Produces full dendrogram | Flat clusters only |
| **k required** | No (cut tree at any k) | Yes (must specify k) |
| **Complexity** | O(n³) or O(n²) | O(n·k·d·iterations) |
| **Memory** | O(n²) for distance matrix | O(n·d) |
| **Scalability** | Poor for large n | Good for large n |

### Metric Comparison

#### Silhouette Score

- **Same formula** for both algorithms
- **Hierarchical**: Can compute at any level of dendrogram
- **K-Means**: Computed once for final clustering

#### Inertia (Within-Cluster Sum of Squares)

- **K-Means**: Directly minimizes inertia
- **Hierarchical (Ward)**: Also minimizes inertia, but greedily
- **Ward ≈ K-Means**: Similar results for compact clusters

```python
# Inertia comparison
from sklearn.metrics import inertia_

# K-Means
km = KMeans(n_clusters=k, n_init=10).fit(X)
km_inertia = km.inertia_

# Ward (Hierarchical)
Z = linkage(X, method='ward')
labels = fcluster(Z, k, criterion='maxclust')
ward_inertia = inertia_(X, labels)
```

#### Stability

- **K-Means**: Multiple initializations → stability via consensus
- **Hierarchical**: Deterministic → stability via bootstrapping

#### Computational Efficiency

| Dataset Size | Hierarchical (Ward) | K-Means |
|--------------|---------------------|---------|
| n < 1000 | Comparable | Faster |
| n = 1000-10000 | Slower | Much faster |
| n > 10000 | Infeasible (O(n³)) | Scales well |

### When to Choose Which

**Choose Hierarchical Clustering when**:
- Need dendrogram/hierarchy visualization
- Don't know k in advance (explore different k)
- Need to preserve pairwise distances (high CPCC)
- Small to medium dataset (n < 5000)
- Want deterministic results
- Data has hierarchical structure (taxonomy, phylogeny)

**Choose K-Means when**:
- Large dataset (n > 5000)
- Need spherical clusters
- Know approximate k
- Want fast, scalable algorithm
- Can run multiple initializations

### Hybrid Approach

```python
# Use hierarchical to find k, then refine with K-Means
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.cluster import KMeans

# Step 1: Hierarchical to determine k
Z = linkage(X, method='ward')
# Evaluate different k using Silhouette on hierarchical results
best_k = ...  # determined from dendrogram or metrics

# Step 2: Refine with K-Means
km = KMeans(n_clusters=best_k, n_init=20).fit(X)
final_labels = km.labels_
```

---

## Summary of Key Metrics

| Metric | Purpose | Range | Interpretation |
|--------|---------|-------|----------------|
| CPCC | Preserves pairwise distances | [-1, 1] | Higher = better dendrogram |
| Silhouette | Cluster quality | [-1, 1] | Higher = better separated |
| Dunn Index | Compactness + separation | [0, ∞) | Higher = better |
| Davies-Bouldin | Cluster similarity | [0, ∞) | Lower = better |
| Calinski-Harabasz | Variance ratio | [0, ∞) | Higher = better |
| Inconsistency | Merge pattern deviation | [0, ∞) | >2 = natural boundary |
| Bootstrap Stability | Cluster reliability | [0, 1] | Higher = more stable |
| Inertia | Within-cluster variance | [0, ∞) | Lower = more compact |
