# Hierarchical Clustering (Agglomerative) - Edge Cases & Limitations

## Table of Contents
- [Computational Cost O(n³) Naive](#computational-cost-on³-naive)
- [Memory O(n²)](#memory-on²)
- [Single Linkage Chaining Effect](#single-linkage-chaining-effect)
- [Complete Linkage Brittle to Outliers](#complete-linkage-brittle-to-outliers)
- [Average Linkage Compromise](#average-linkage-compromise)
- [Ward Linkage for Compact Clusters](#ward-linkage-for-compact-clusters)
- [Distance Metric Appropriateness](#distance-metric-appropriateness)
- [Scaling Essential](#scaling-essential)
- [Cutting Dendrogram (Height vs. k)](#cutting-dendrogram-height-vs-k)
- [Correlation vs. Distance Metrics](#correlation-vs-distance-metrics)
- [Large N Limitations](#large-n-limitations)
- [Stability (No Randomness)](#stability-no-randomness)
- [Feature Importance via Cophenetic Contributions](#feature-importance-via-cophenetic-contributions)

---

## Computational Cost O(n³) Naive

### The Naive Algorithm

The straightforward implementation of agglomerative clustering has cubic time complexity.

```
Procedure:
1. Compute n×n distance matrix: O(n²)
2. Repeat (n-1) times:
   a. Find minimum in distance matrix: O(n²)
   b. Merge two closest clusters: O(n)
   c. Update distance matrix row/column: O(n)
   
Total: O(n²) + (n-1) × [O(n²) + O(n) + O(n)] = O(n³)
```

### Complexity Breakdown

| Step | Naive | Optimized (Priority Queue) |
|------|-------|---------------------------|
| Initial distance computation | O(n²) | O(n²) |
| Find minimum distance | O(n²) | O(log n) |
| Update after merge | O(n) | O(n log n) |
| Total per iteration | O(n²) | O(n log n) |
| **Total complexity** | **O(n³)** | **O(n² log n)** |

### Real-World Impact

```python
import numpy as np
import time

# Time complexity demonstration
n_values = [100, 200, 500, 1000]
times = []

for n in n_values:
    X = np.random.rand(n, 10)
    start = time.time()
    # Simulated O(n³) behavior
    dist_matrix = np.linalg.norm(X[:, None] - X[None, :], axis=2)
    for i in range(n-1):
        # O(n²) find minimum
        np.min(dist_matrix + np.eye(n-i) * 1e10)
    elapsed = time.time() - start
    times.append(elapsed)

# Expected: time roughly triples when n doubles (cubic growth)
```

### Comparison Table

| n (samples) | O(n³) operations | Time (relative) |
|-------------|------------------|-----------------|
| 100 | 1 × 10⁶ | 1× |
| 500 | 125 × 10⁶ | 125× |
| 1,000 | 1 × 10⁹ | 1,000× |
| 5,000 | 125 × 10⁹ | 125,000× |
| 10,000 | 1 × 10¹² | 1,000,000× |

### Optimized Implementations

**SciPy's approach** (for specific linkage methods):
- Uses priority queues and nearest-neighbor chains
- Achieves O(n²) for some linkage methods (single linkage)
- Ward, average, complete still approximately O(n² log n)

```python
from scipy.cluster.hierarchy import linkage
# For n=10000, this is feasible with O(n²) memory but not O(n³) time
Z = linkage(X, method='ward')  # Uses optimized algorithm
```

---

## Memory O(n²)

### Distance Matrix Memory Requirement

The complete distance matrix requires storing n(n-1)/2 pairwise distances.

```
Memory for distance matrix = n(n-1)/2 × 8 bytes (float64)
```

### Memory Table

| n (samples) | Distance pairs | Memory (MB) |
|-------------|----------------|-------------|
| 1,000 | ~500,000 | 4 MB |
| 5,000 | ~12,500,000 | 100 MB |
| 10,000 | ~50,000,000 | 400 MB |
| 50,000 | ~1,250,000,000 | 10 GB |
| 100,000 | ~5,000,000,000 | 40 GB |

### Memory Optimization Techniques

#### 1. Sparse Distance Matrix

```python
from scipy.sparse import csr_matrix
import numpy as np

# Only store k-nearest neighbors distances
def sparse_distance_matrix(X, k=50):
    # Compute only k nearest neighbors for each point
    # Memory: O(n×k) instead of O(n²)
    pass
```

#### 2. Incremental Distance Computation

```python
# Don't store full matrix; compute distances on-demand
# Trade-off: higher time complexity, lower memory
def compute_distance_on_demand(X, i, j):
    return np.linalg.norm(X[i] - X[j])
```

#### 3. Using BIRCH or Mini-Batch Hierarchical

```python
from sklearn.cluster import Birch

# BIRCH: Build tree, then cluster leaf centroids
birch = Birch(n_clusters=None, threshold=0.5)
birch.fit(X)
# Memory efficient for large n
```

### Memory Error Example

```python
import numpy as np
from scipy.cluster.hierarchy import linkage

X = np.random.rand(50000, 10)  # 50k samples
# linkage(X, 'ward')  # MemoryError! n² = 2.5B entries

# Solution: Use approximate methods or sampling
indices = np.random.choice(len(X), 5000, replace=False)
X_sample = X[indices]
Z = linkage(X_sample, 'ward')  # Feasible
```

---

## Single Linkage Chaining Effect

### The Problem

Single linkage tends to produce long, chain-like clusters because it only considers the nearest points.

### Visualization

```
Single Linkage Chaining:

Data points arranged in a chain:
  A ●──● B ●──● C ●──● D ●──● E

Single linkage merges:
1. A-B (closest)
2. (AB)-C (B is closest to C)
3. (ABC)-D (C is closest to D)
4. (ABCD)-E (D is closest to E)

Result: All points in one chain cluster, even though they're spread out!
```

### Contrast with Data Structure

```
True clusters (if compact):
  Cluster 1:   ●  ●  ●     Cluster 2:   ●  ●  ●
                ●  ●  ●                 ●  ●  ●

Single linkage result:
  ●──●──●──●──●──●──●──●──●──●  (one long chain!)

Why? Single linkage only looks at nearest neighbor between clusters.
If A is close to B, and B is close to C, then A connects to C through B.
```

### Mathematical Explanation

```
For single linkage:
d(C_i, C_j) = min_{x∈C_i, y∈C_j} d(x, y)

Once A and B merge, any point close to B is considered "close" to cluster AB.
This propagates through the chain.
```

### When Chaining is Problematic

| Scenario | Issue |
|----------|-------|
| Well-separated clusters | Merges them via bridging points |
| Outliers between clusters | Connects unrelated clusters |
| Non-compact structures | Produces unrealistic clusters |
| Noise in data | Noise points can chain clusters |

### When Chaining is Desirable

| Scenario | Benefit |
|----------|---------|
| Cascading failures | Models fault propagation |
| Phylogenetic trees | Shows evolutionary relationships |
| Connected components | Finds graph connectivity |
| Manifold learning | Follows data manifold |

### Example: Chaining Problem

```python
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
import matplotlib.pyplot as plt

# Create two well-separated clusters
cluster1 = np.random.randn(50, 2) + [0, 0]
cluster2 = np.random.randn(50, 2) + [5, 5]

# Add a chain of points connecting them
chain = np.array([[i, i] for i in np.linspace(0, 5, 10)])

X = np.vstack([cluster1, chain, cluster2])

# Single linkage - chain causes merging!
Z_single = linkage(X, method='single')
labels_single = fcluster(Z_single, t=2, criterion='maxclust')
# Result: Often all points in one cluster due to chain

# Ward linkage - resistant to chaining
Z_ward = linkage(X, method='ward')
labels_ward = fcluster(Z_ward, t=2, criterion='maxclust')
# Result: Correctly identifies two clusters
```

---

## Complete Linkage Brittle to Outliers

### The Problem

Complete linkage uses the farthest points to determine cluster distance, making it sensitive to outliers.

### Visualization

```
Cluster A: {1, 2, 3, 100}  (100 is an outlier)
Cluster B: {4, 5, 6}

Complete linkage distance:
d(A, B) = max distance between any point in A and any point in B
        = max(100-4, 100-5, 100-6, ...) = 96 (artificially large!)

Single linkage would give:
d(A, B) = min(1-4, 1-5, ..., 3-6, ...) = ~3 (pays attention to inliers)
```

### Example with Outliers

```
Data points:
  Cluster 1 (compact): A(0,0), B(1,0), C(0,1)
  Cluster 2 (compact): D(10,10), E(11,10), F(10,11)
  Outlier: G(5,5) - equidistant-ish to both

Complete linkage:
  Distance(Cluster1, G) = max(A-G, B-G, C-G) = max(7.07, 6.32, 6.32) = 7.07
  Distance(Cluster2, G) = max(D-G, E-G, F-G) = similar
  
  → G might merge with either cluster, pulling them together!
  Result: One big cluster instead of two separate ones.

Ward linkage:
  Uses variance, less sensitive to single outlier
  → Better handles this case
```

### Mathematical Explanation

```
Complete linkage:
d(C_i, C_j) = max_{x∈C_i, y∈C_j} d(x, y)

One outlier in either cluster dictates the distance.
If C_i has an outlier point x_out:
d(C_i, C_j) ≈ d(x_out, nearest in C_j)  # Outlier dominates
```

### Comparison Table

| Linkage | Outlier Effect | Cluster Shape |
|---------|----------------|---------------|
| Single | Low sensitivity | Chain-like |
| Complete | **High sensitivity** | Compact, but outliers merge clusters prematurely |
| Average | Moderate | Balanced |
| Ward | Low (uses variance) | Compact |

### Mitigation Strategies

```python
# Strategy 1: Remove outliers before clustering
from sklearn.neighbors import LocalOutlierFactor

lof = LocalOutlierFactor(n_neighbors=20)
outlier_mask = lof.fit_predict(X) == 1
X_clean = X[outlier_mask]

# Strategy 2: Use robust linkage (average or Ward)
Z = linkage(X, method='ward')  # Less sensitive to outliers

# Strategy 3: Use robust distance metric (Manhattan)
Z = linkage(X, method='complete', metric='cityblock')  # Less outlier effect
```

---

## Average Linkage Compromise

### Position Among Linkage Methods

Average linkage (UPGMA) is a middle ground between single and complete linkage.

### Comparison Triangle

```
              Sensitive to Outliers
                     ↑
                    /|\
                   / | \
                  /  |  \
                 /   |   \
                /    |    \
               /     |     \
              /      |      \
             /       |       \
            /        |        \
           /         |         \
          /          |          \
         /           |           \
        ↓            ↓            ↓
  Single Linkage  Average Linkage  Complete Linkage
  (Chaining)     (Compromise)     (Brittle to outliers)
  
  Compactness:  Low ←────────→ High
  Outlier Sensitivity: High ←──→ Low
```

### When Average Linkage is Optimal

| Scenario | Why Average Linkage |
|----------|---------------------|
| Moderate outlier presence | Not as sensitive as complete, not as loose as single |
| Unknown cluster shape | Reasonable default choice |
| Biological data (UPGMA) | Standard for phylogenetic trees |
| General-purpose clustering | Balanced approach |

### Example Comparison

```python
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster

# Data with moderate outliers
X = np.array([
    [0, 0], [1, 0], [0, 1], [1, 1],      # Cluster 1
    [10, 10], [11, 10], [10, 11], [11, 11], # Cluster 2
    [5, 5]  # Moderate outlier
])

Z_single = linkage(X, method='single')
Z_complete = linkage(X, method='complete')
Z_average = linkage(X, method='average')

# Single: Chain effect includes outlier with both clusters
# Complete: Outlier might keep clusters apart (farthest point effect)
# Average: Compromise - outlier partially connects but doesn't dominate
```

---

## Ward Linkage for Compact Clusters

### Key Property

Ward's method explicitly minimizes within-cluster variance, producing compact, spherical clusters.

### Mathematical Foundation

```
Ward merge criterion:
Δ(C_i ∪ C_j) = (|C_i|·|C_j|)/(|C_i|+|C_j|) × ||μ_i - μ_j||²

This is the increase in total within-cluster sum of squares (WCSS) after merging.
Ward ALWAYS chooses the merge that minimizes variance increase.
```

### When Ward is Optimal

| Data Characteristic | Ward Performance |
|---------------------|------------------|
| Compact, spherical clusters | Excellent |
| Similar cluster sizes | Good |
| Euclidean space | Required (mathematically) |
| Outliers present | Robust (uses variance) |
| Non-spherical clusters | Poor |

### Comparison with K-Means

```python
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.cluster import KMeans

X = np.random.randn(100, 2) + [0, 0]  # Spherical cluster

# Ward hierarchical
Z = linkage(X, method='ward')
labels_ward = fcluster(Z, t=1, criterion='distance')

# K-means
km = KMeans(n_clusters=1, n_init=10).fit(X)
labels_km = km.labels_

# Both minimize within-cluster variance!
# Ward: Greedy, hierarchical approach
# K-means: Iterative, direct optimization
```

### Limitation: Shape Constraint

```
Ward assumes spherical clusters:

Good case (spherical):
  ●●●
 ●●●●●  → Ward finds these easily
  ●●●

Bad case (non-spherical):
  ●   ●
    ●   ●
  ●   ●   → Ward fails, forces spherical shape
    ●   ●
  ●   ●
```

### Ward Requires Euclidean Distance

```python
# CORRECT:
Z = linkage(X, method='ward', metric='euclidean')  # Default

# INCORRECT:
Z = linkage(X, method='ward', metric='cosine')  # ERROR! Mathematically invalid
```

The Ward criterion is derived from squared Euclidean distance between centroids. Using other metrics violates the mathematical foundation.

---

## Distance Metric Appropriateness

### Choosing the Right Metric

The distance metric must match the data characteristics and linkage method.

### Metric-Data Mismatch Problems

#### Example 1: High-Dimensional Data with Euclidean

```
Curse of dimensionality: In high dimensions, Euclidean distances become uniform.

1000 dimensions:
  d(x, y) ≈ constant for all pairs
  → All points seem equally distant
  → Clustering meaningless

Solution: Use cosine distance (orientation matters, not magnitude)
```

#### Example 2: Text Data with Euclidean

```
Documents as TF-IDF vectors:
  Doc1: [0.1, 0.3, 0.0, ...] (topic A)
  Doc2: [0.2, 0.4, 0.1, ...] (topic A)
  Doc3: [0.0, 0.1, 0.9, ...] (topic B)

Euclidean: Measures absolute difference in counts
Cosine: Measures angular difference (topic similarity)

Better: Use cosine distance for text
```

#### Example 3: Time Series with Euclidean

```
Time series: Shape matters more than absolute values

Series 1: [1, 2, 3, 4, 5]
Series 2: [11, 12, 13, 14, 15]  (same shape, different magnitude)

Euclidean distance: Large (due to magnitude difference)
Dynamic Time Warping: Small (recognizes same shape)

Better: Use DTW or correlation-based distance
```

### Metric Selection Guide

| Data Type | Recommended Metric | Why |
|-----------|-------------------|-----|
| Continuous, scaled | Euclidean | Standard, isotropic |
| Continuous, outliers | Manhattan | Robust to outliers |
| High-dimensional | Cosine | Focuses on direction |
| Text/documents | Cosine | Topic similarity |
| Binary/categorical | Jaccard/Hamming | Set similarity |
| Time series | DTW/Correlation | Shape-based |
| Gene expression | Correlation | Pattern similarity |
| Mixed types | Gower | Handles mixed data |

### Scaling Impact on Distance

```python
from sklearn.preprocessing import StandardScaler
import numpy as np

# Unscaled data
X = np.array([
    [1, 1000],  # Feature 2 dominates distance!
    [2, 1010],
    [3, 1020]
])

# Euclidean distances (unscaled) - feature 2 dominates
dist_unscaled = np.linalg.norm(X[0] - X[1])  # ≈ 10.05 (feature 2: 10)

# Scaled data
X_scaled = StandardScaler().fit_transform(X)
dist_scaled = np.linalg.norm(X_scaled[0] - X_scaled[1])  # Both features matter
```

---

## Scaling Essential

### Why Scale Data Before Clustering

Hierarchical clustering (and distance-based methods) are sensitive to feature scales.

### Unscaled Data Problem

```
Example: Customer data
  Feature 1: Age (0-100)
  Feature 2: Income (0-1,000,000)

Point A: [25, 50000]
Point B: [30, 52000]
Point C: [25, 200000]

Distances (Euclidean):
  d(A, B) = sqrt((25-30)² + (50000-52000)²) ≈ 2000.006  (income dominates!)
  d(A, C) = sqrt((25-25)² + (50000-200000)²) ≈ 150000

→ Income completely dominates clustering!
→ Age (25 vs 30) is irrelevant in comparison
```

### Effect on Dendrogram

```
Unscaled dendrogram:
  ^
  |                    +-----------+
  |                   /             \    ← Based only on income
  |              +---+               +---+
  |             /                       \
  +------------+                         +---->
   Low income         High income

Scaled dendrogram:
  ^
  |              +-------+
  |             /         \      ← Based on both age and income
  |        +---+           +---+
  |       /                     \
  +------+                       +---->
   Young, Low     Older, Higher
```

### Scaling Methods

| Method | Formula | When to Use |
|--------|---------|-------------|
| StandardScaler | (x-μ)/σ | Most cases, assumes Gaussian |
| MinMaxScaler | (x-min)/(max-min) | Bounded range needed [0,1] |
| RobustScaler | (x-median)/IQR | Outliers present |
| MaxAbsScaler | x/\|max\| | Sparse data |
| Normalizer | x/‖x‖ | Direction matters (text) |

### Code Example

```python
from sklearn.preprocessing import StandardScaler, RobustScaler
from scipy.cluster.hierarchy import linkage, dendrogram

# Before scaling - BAD
Z_bad = linkage(X, method='ward')  # Income dominates

# After scaling - GOOD
X_scaled = StandardScaler().fit_transform(X)
Z_good = linkage(X_scaled, method='ward')  # Balanced features

# With outliers - use robust scaling
X_robust = RobustScaler().fit_transform(X_with_outliers)
Z_robust = linkage(X_robust, method='ward')
```

### When Scaling is Less Critical

- All features have same scale/nature (e.g., all pixel values 0-255)
- Using certain distance metrics (e.g., cosine is scale-invariant)
- Using correlation-based distance

---

## Cutting Dendrogram (Height vs. k)

### Two Approaches to Extract Flat Clusters

#### Method 1: Cut at Height t

```python
from scipy.cluster.hierarchy import fcluster

# Cut at height (distance threshold)
labels = fcluster(Z, t=5.0, criterion='distance')
# Result: Variable number of clusters depending on dendrogram structure
```

#### Method 2: Cut for k Clusters

```python
# Cut to get exactly k clusters
labels = fcluster(Z, k=3, criterion='maxclust')
# Result: Exactly 3 clusters (height determined automatically)
```

### Height-Based Cutting

```
Dendrogram:

  ^
  |              +-------+
  |             /         \        ← Cut at height h=7
  |        +---+           +---+
  |       /     ↑               \
  |   +--+      ↑ Cut line       +--+
  |  /           ↑                   \
  +-------------+-------------------+---->
  
Count vertical lines intersecting cut line = number of clusters

If cut at h=7:
  - Intersection count = 3
  - Result: 3 clusters

If cut at h=3:
  - Intersection count = 5
  - Result: 5 clusters
```

### k-Based Cutting

```
Goal: Get exactly k=3 clusters

  ^
  |              +-------+
  |             /         \    
  |        +---+           +---+
  |       /                     \
  |   +--+                        +--+
  |  /                              \
  +-----------------------------------+-->
   
Algorithm: Find smallest height h where cut yields ≤ k clusters
For k=3: Find height where exactly 3 vertical lines remain
```

### Trade-offs

| Aspect | Height Cut | k Cut |
|--------|------------|------|
| Cluster count | Variable | Fixed |
| Interpretability | Distance threshold | Direct k specification |
| Use case | When distance threshold known | When k is predetermined |
| Problem | Need to choose good height | Need to know k |

### Automated Height Selection

```python
def find_optimal_height(Z, X, max_k=10):
    """Find height using elbow method on dendrogram."""
    from sklearn.metrics import silhouette_score
    
    heights = []
    scores = []
    
    for k in range(2, max_k + 1):
        labels = fcluster(Z, k, criterion='maxclust')
        score = silhouette_score(X, labels)
        heights.append(Z[-k+1, 2])  # Approximate height for k
        scores.append(score)
    
    # Elbow point = optimal k
    # Then convert to height
    return optimal_height
```

---

## Correlation vs. Distance Metrics

### Fundamental Difference

**Distance metrics**: Measure dissimilarity (larger = more different)
**Correlation metrics**: Measure similarity (larger = more similar)

### Converting Correlation to Distance

```python
# Correlation similarity: range [-1, 1]
corr = np.corrcoef(X)  # Similarity matrix

# Convert to distance:
# Method 1: 1 - correlation
dist1 = 1 - corr

# Method 2: sqrt(2*(1 - corr))  (converts to Euclidean in angular space)
dist2 = np.sqrt(2 * (1 - corr))

# Method 3: arccos(corr) / pi  (angular distance)
dist3 = np.arccos(np.clip(corr, -1, 1)) / np.pi
```

### When to Use Correlation Distance

| Data Type | Use Correlation | Why |
|-----------|-----------------|-----|
| Time series | Yes | Pattern similarity, not magnitude |
| Gene expression | Yes | Co-expression patterns |
| Stock prices | Yes | Similar trends, not levels |
| Image features | Maybe | If orientation matters |
| Standard features | No | Euclidean more interpretable |

### Example: Time Series Clustering

```
Time series A: [1, 2, 3, 4, 5]  (trending up)
Time series B: [101, 102, 103, 104, 105]  (same trend, different level)

Euclidean distance: Very large (≈ 141.4)
→ A and B appear very different!

Correlation distance: Very small (≈ 0)
→ A and B are perfectly correlated!

Which is correct? Depends on the question:
- "Are values similar?" → Euclidean
- "Are patterns similar?" → Correlation
```

### Code Example

```python
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist

X = np.array([
    [1, 2, 3, 4, 5],
    [101, 102, 103, 104, 105],
    [1, 1, 2, 3, 3],
    [100, 101, 102, 103, 104]
])

# Using Euclidean distance
Z_euclidean = linkage(X, method='average', metric='euclidean')

# Using correlation distance
corr_dist = 1 - np.corrcoef(X)  # Convert correlation to distance
# Or use scipy's built-in:
Z_corr = linkage(X, method='average', metric='correlation')
```

---

## Large N Limitations

### The Scalability Problem

Hierarchical clustering does not scale to large datasets.

### Complexity Comparison

| Algorithm | Time | Memory | Max n (practical) |
|-----------|------|--------|-------------------|
| Hierarchical (naive) | O(n³) | O(n²) | ~1,000 |
| Hierarchical (optimized) | O(n² log n) | O(n²) | ~10,000 |
| K-Means | O(n·k·d·iter) | O(n·d) | ~1,000,000+ |
| BIRCH | O(n) | O(k) | ~10,000,000+ |
| DBSCAN | O(n log n) | O(n) | ~100,000+ |

### Practical Limits

```python
# Typical limits on standard hardware (16GB RAM):
# - n ≤ 5,000: Hierarchical feasible (O(n²) = 25M entries)
# - n ≤ 10,000: Possible with memory optimization
# - n > 10,000: Use alternative methods
```

### Solutions for Large N

#### 1. Sampling

```python
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster

# Sample a subset
n_samples = 5000
indices = np.random.choice(len(X), n_samples, replace=False)
X_sample = X[indices]

# Cluster the sample
Z = linkage(X_sample, method='ward')
labels_sample = fcluster(Z, k=5, criterion='maxclust')

# Assign remaining points to nearest cluster centroid
# (Hierarchical doesn't have centroids, use alternative approach)
```

#### 2. Use BIRCH

```python
from sklearn.cluster import Birch

# BIRCH: Builds CF tree, then applies clustering to leaf nodes
birch = Birch(n_clusters=10, threshold=0.5)
birch.fit(X)  # O(n) time, low memory
labels = birch.labels_
```

#### 3. Mini-Batch Hierarchical

```python
# Step 1: Use K-Means to reduce to centroids
from sklearn.cluster import MiniBatchKMeans

kmeans = MiniBatchKMeans(n_clusters=1000, batch_size=1000)
centroid_labels = kmeans.fit_predict(X)
centroids = kmeans.cluster_centers_

# Step 2: Apply hierarchical to centroids
Z = linkage(centroids, method='ward')
# Then map back to original points
```

#### 4. Approximate Methods

```python
# Use approximate nearest neighbors for distance matrix
from sklearn.neighbors import NearestNeighbors

nn = NearestNeighbors(n_neighbors=50, algorithm='kd_tree')
nn.fit(X)
# Only compute distances to k-nearest neighbors, not all pairs
```

### When NOT to Use Hierarchical

- n > 10,000: Use K-Means, BIRCH, or other scalable methods
- Streaming data: Hierarchical needs all data at once
- Real-time clustering: Too slow for updates

---

## Stability (No Randomness)

### Deterministic Nature

Unlike K-Means, agglomerative hierarchical clustering is deterministic (same input → same output).

### Implications

| Aspect | Hierarchical | K-Means |
|--------|--------------|---------|
| Randomness | None | Initialization sensitive |
| Reproducibility | Always same | Depends on init |
| Stability assessment | Bootstrapping | Multiple runs |
| Variance | Zero | Can be high |

### Code Demonstration

```python
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster

X = np.random.rand(100, 5)

# Run hierarchical multiple times
labels1 = fcluster(linkage(X, 'ward'), k=3, criterion='maxclust')
labels2 = fcluster(linkage(X, 'ward'), k=3, criterion='maxclust')

print(np.array_equal(labels1, labels2))  # True - always identical!

# Compare to K-Means
from sklearn.cluster import KMeans
km1 = KMeans(n_clusters=3, n_init=1, init='random').fit(X)
km2 = KMeans(n_clusters=3, n_init=1, init='random').fit(X)
print(np.array_equal(km1.labels_, km2.labels_))  # Probably False!
```

### Advantages of Determinism

1. **Reproducibility**: Results are always the same
2. **Debugging**: Easier to trace issues
3. **Comparison**: No need for multiple runs
4. **Production**: Consistent predictions

### Disadvantages of Determinism

1. **No ensemble**: Can't average multiple runs
2. **Local optimum**: Greedy algorithm, can't escape
3. **Sensitive to noise**: Single outlier can change whole tree
4. **No randomness**: Can't use stochastic methods to improve

### Assessing Stability Without Randomness

Since hierarchical is deterministic, use these methods:

```python
# 1. Bootstrap (resample data, not algorithm)
def bootstrap_stability(X, n_bootstrap=100):
    n = len(X)
    stability_matrix = np.zeros((n, n))
    
    for b in range(n_bootstrap):
        idx = np.random.choice(n, n, replace=True)
        X_boot = X[idx]
        Z = linkage(X_boot, 'ward')
        labels = fcluster(Z, k=3, criterion='maxclust')
        # Map back and record co-occurrences
        # ...
    
    return stability_matrix

# 2. Feature perturbation
def feature_stability(X, n_perturb=100):
    n, d = X.shape
    stability_matrix = np.zeros((n, n))
    
    for p in range(n_perturb):
        X_pert = X + np.random.randn(*X.shape) * 0.01
        Z = linkage(X_pert, 'ward')
        labels = fcluster(Z, k=3, criterion='maxclust')
        # ...
    
    return stability_matrix
```

---

## Feature Importance via Cophenetic Contributions

### Concept

Determine which features contribute most to the pairwise distances preserved in the dendrogram.

### Method: Feature-wise Cophenetic Correlation

```python
import numpy as np
from scipy.cluster.hierarchy import linkage, cophenet
from scipy.spatial.distance import pdist

def feature_importance_cophenetic(X, method='ward'):
    """
    Compute feature importance based on cophenetic correlation
    when using only subsets of features.
    """
    n, d = X.shape
    
    # Full clustering with all features
    Z_full = linkage(X, method=method)
    coph_full, coph_dists_full = cophenet(Z_full, pdist(X))
    
    feature_importance = np.zeros(d)
    
    for i in range(d):
        # Cluster using only feature i
        X_single = X[:, i].reshape(-1, 1)
        Z_single = linkage(X_single, method=method)
        coph_single, _ = cophenet(Z_single, pdist(X_single))
        
        # Importance = how much this feature contributes to full CPCC
        feature_importance[i] = coph_single
    
    # Normalize
    feature_importance = feature_importance / feature_importance.sum()
    
    return feature_importance
```

### Alternative: Distance Contribution

```python
def distance_contribution(X, Z, method='ward'):
    """
    Measure how much each feature contributes to the distances
    that determine the dendrogram structure.
    """
    n, d = X.shape
    feature_contrib = np.zeros(d)
    
    # Get the cophenetic distances
    from scipy.cluster.hierarchy import cophenet
    from scipy.spatial.distance import pdist
    
    coph_corr, coph_dists = cophenet(Z, pdist(X))
    
    # For each merge in the dendrogram
    for i in range(len(Z)):
        cluster_i = int(Z[i, 0])
        cluster_j = int(Z[i, 1])
        merge_height = Z[i, 2]
        
        # Compute feature-wise distances for this merge
        # (Simplified - in practice, need to track cluster members)
        # ...
    
    return feature_contrib
```

### Feature Importance Visualization

```
Feature importance based on cophenetic correlation:

Feature 1 (e.g., Age):      ████████████  0.35
Feature 2 (e.g., Income):   ████████████████  0.50
Feature 3 (e.g., Height):   ██  0.10
Feature 4 (e.g., Weight):   ██  0.05

→ Income and Age are most important for clustering structure
→ Height and Weight contribute little
```

### Application: Feature Selection

```python
# Use feature importance to select relevant features
def select_features_hierarchical(X, threshold=0.1):
    importance = feature_importance_cophenetic(X)
    
    # Keep features above threshold
    selected = importance > threshold
    
    X_selected = X[:, selected]
    
    # Re-cluster with selected features
    Z = linkage(X_selected, method='ward')
    
    return Z, selected
```

### Limitations

1. **Correlation between features**: Importance may be split between correlated features
2. **Non-linear contributions**: May miss interaction effects
3. **Linkage-dependent**: Different linkage methods highlight different features
4. **Computationally expensive**: Requires re-clustering for each feature subset

---

## Summary of Edge Cases

| Edge Case | Problem | Solution |
|-----------|---------|----------|
| Large n (O(n³)) | Too slow | Use BIRCH, sample, or K-Means |
| Memory (O(n²)) | Runs out of RAM | Sparse matrices, incremental |
| Single linkage chaining | Long chain clusters | Use Ward or complete |
| Complete linkage + outliers | Merges distant clusters | Use Ward or average |
| No scaling | Dominant features | Always scale data first |
| Wrong distance metric | Meaningless clusters | Match metric to data type |
| Ward + non-Euclidean | Invalid results | Use Euclidean with Ward |
| Cutting dendrogram | Choose height or k | Use silhouette to decide |
| Large datasets | Infeasible | Use alternative algorithms |
| Correlation vs distance | Confusion | Convert properly (1-corr) |
