# Hierarchical Clustering (Agglomerative) - Interview Questions

## Table of Contents
- [Junior Level (Q1-Q10)](#junior-level-q1-q10)
- [Mid Level (Q11-Q20)](#mid-level-q11-q20)
- [Senior Level (Q21-Q25)](#senior-level-q21-q25)
- [Staff Level (Q26-Q30)](#staff-level-q26-q30)

---

## Junior Level (Q1-Q10)

### Q1: What is the key difference between agglomerative and divisive hierarchical clustering?

**Answer:** Agglomerative is bottom-up (each point starts as its own cluster, merge iteratively), while divisive is top-down (start with all points in one cluster, split iteratively). Agglomerative is more common because it's computationally feasible.

```
Agglomerative: n → n-1 → ... → 1 cluster
Divisive: 1 → 2 → ... → n clusters
```

### Q2: Name the four main linkage criteria used in agglomerative clustering.

**Answer:**
1. **Single linkage** (nearest neighbor)
2. **Complete linkage** (farthest neighbor)
3. **Average linkage** (UPGMA - average of all pairwise distances)
4. **Ward's method** (minimum variance)

### Q3: Which linkage method requires Euclidean distance and why?

**Answer:** Ward's method requires Euclidean distance (specifically squared Euclidean) because it's derived mathematically from minimizing within-cluster variance:

```
Ward distance = (|C_i|·|C_j|)/(|C_i|+|C_j|) × ||μ_i - μ_j||²
```

This formula comes from the squared Euclidean distance between centroids. Using other metrics violates the mathematical foundation.

### Q4: What is a dendrogram and how do you read it?

**Answer:** A dendrogram is a tree diagram showing the hierarchical merging of clusters.
- **Leaves (bottom)**: Individual data points
- **Branches**: Merge operations
- **Height (y-axis)**: Distance at which clusters merged
- **Cut at height h**: Horizontal line at height h gives number of clusters where it intersects vertical lines

### Q5: How do you extract k clusters from a dendrogram?

**Answer:** Two main methods:
1. **Cut at height**: `fcluster(Z, t=h, criterion='distance')` - horizontal cut
2. **Cut for k**: `fcluster(Z, k=k, criterion='maxclust')` - get exactly k clusters

```python
from scipy.cluster.hierarchy import fcluster
labels = fcluster(Z, k=3, criterion='maxclust')  # Exactly 3 clusters
```

### Q6: What is the cophenetic correlation coefficient (CPCC)?

**Answer:** CPCC measures how well the dendrogram preserves the original pairwise distances.

```
CPCC = correlation(original_pairwise_distances, cophenetic_distances)

Where cophenetic distance = height where two points first merge in dendrogram.

Range: [-1, 1], closer to 1 = better preservation.
```

### Q7: Why is single linkage prone to the "chaining effect"?

**Answer:** Single linkage uses the minimum distance between clusters. Once two clusters are merged, any point close to any member of the merged cluster can join via the "nearest neighbor chain." This causes long, chain-like clusters instead of compact ones.

```
Example: A-B(2), B-C(2), C-D(2) → Single linkage merges all at ~height 2
         Result: A-B-C-D chain, even if A and D are far apart (6 units)
```

### Q8: What is the time complexity of naive agglomerative clustering?

**Answer:** O(n³) where n is the number of data points.
- Compute n×n distance matrix: O(n²)
- (n-1) merges, each requiring O(n²) to find minimum and O(n) to update
- Total: O(n³)

Optimized algorithms can achieve O(n² log n) or even O(n²) for specific linkage methods.

### Q9: Why must you scale your data before hierarchical clustering?

**Answer:** Distance-based clustering is sensitive to feature scales. If one feature has a larger scale (e.g., income in thousands vs. age in tens), it dominates the distance calculation.

```python
# Without scaling - income dominates
X = [[25, 30000], [30, 32000], [25, 200000]]
# Distances dominated by income differences

# With scaling - both features matter
from sklearn.preprocessing import StandardScaler
X_scaled = StandardScaler().fit_transform(X)
```

### Q10: How is hierarchical clustering different from K-Means in terms of determinism?

**Answer:** Hierarchical clustering is **deterministic** (same input always gives same output), while K-Means is **non-deterministic** (random initialization can give different results). This makes hierarchical reproducible but unable to "retry" for better solutions.

---

## Mid Level (Q11-Q20)

### Q11: Compare Ward, single, complete, and average linkage. When would you use each?

**Answer:**

| Linkage | Merge Criterion | Cluster Shape | Outlier Sensitivity | Use Case |
|---------|----------------|---------------|---------------------|----------|
| Single | Min distance | Chain-like | Low | Manifold structure, connectivity |
| Complete | Max distance | Compact | High | Well-separated, compact clusters |
| Average | Avg distance | Moderate | Moderate | General purpose, compromise |
| Ward | Min variance | Compact, spherical | Low | Similar to K-Means, compact clusters |

**When to use:**
- **Ward**: When you want K-Means-like results with hierarchy; Euclidean data
- **Single**: When clusters are connected but not compact (e.g., gene flow)
- **Complete**: When you need compact clusters and have clean data (no outliers)
- **Average**: Default choice when unsure; balanced approach

### Q12: What is the inconsistency coefficient and how is it used?

**Answer:** The inconsistency coefficient measures how much a merge deviates from the pattern of merges in its subtree.

```
inconsistency = (merge_height - mean_subtree_heights) / std_subtree_heights
```

**Usage:**
- Values > 2.0 suggest natural cluster boundaries
- Can be used to cut dendrogram (alternative to height or k)
- Considers statistical pattern of merges, not just absolute height

```python
from scipy.cluster.hierarchy import inconsistent
R = inconsistent(Z, d=3)  # d = number of levels to consider
# R[i, 3] = inconsistency coefficient for node i
```

### Q13: Explain the Lance-Williams formula and why it's useful.

**Answer:** The Lance-Williams formula provides a recursive way to update distances after a merge without recomputing all pairwise distances.

```
d(C_k, C_i∪C_j) = α_i·d(C_k,C_i) + α_j·d(C_k,C_j) + β·d(C_i,C_j) + γ·|d(C_k,C_i) - d(C_k,C_j)|
```

Different linkage methods use different parameters (α_i, α_j, β, γ), allowing a unified implementation.

**Benefits:**
- Computational efficiency (O(n) update instead of O(n²))
- Unified algorithm for all linkage methods
- Easy to add new linkage criteria

### Q14: How do you decide where to cut a dendrogram to get meaningful clusters?

**Answer:** Several methods:

1. **Visual elbow method**: Look for largest vertical gap in dendrogram
2. **Silhouette score**: Compute for different k, choose k with highest score
3. **Cophenetic correlation**: Choose linkage/method that maximizes CPCC
4. **Inconsistency coefficient**: Cut where inconsistency > threshold (e.g., 2.0)
5. **Domain knowledge**: Use known k from problem context

```python
from sklearn.metrics import silhouette_score
best_k, best_score = 2, -1
for k in range(2, 10):
    labels = fcluster(Z, k, criterion='maxclust')
    score = silhouette_score(X, labels)
    if score > best_score:
        best_k, best_score = k, score
```

### Q15: What is the memory complexity of hierarchical clustering and how can you handle large datasets?

**Answer:** Memory complexity is O(n²) for storing the n×n distance matrix.

**For large datasets (n > 10,000):**
1. **Sampling**: Cluster a random subset, assign rest to nearest cluster
2. **BIRCH algorithm**: Builds tree structure, O(n) memory
3. **Feature reduction**: PCA before clustering
4. **Mini-batch approach**: K-Means to get centroids, then hierarchical on centroids
5. **Approximate methods**: Use k-nearest neighbors instead of full distance matrix

```python
from sklearn.cluster import Birch
birch = Birch(n_clusters=None, threshold=0.5)
birch.fit(X)  # Memory efficient
```

### Q16: Why does Ward's method produce results similar to K-Means?

**Answer:** Both minimize within-cluster variance (inertia):

- **K-Means**: Iteratively reassigns points to minimize `Σ ||x - μ||²`
- **Ward**: Greedily merges clusters to minimize increase in `Σ ||x - μ||²`

Both assume spherical clusters and use Euclidean distance. Ward is essentially a hierarchical, greedy version of K-Means.

```python
# Both minimize same objective:
Ward:    minimize ↑ increase in variance at each merge
K-Means: minimize ↓ total variance directly
```

### Q17: How do you compute cluster stability for hierarchical clustering?

**Answer:** Since hierarchical is deterministic, use bootstrapping (resample data, not algorithm):

```python
def bootstrap_stability(X, n_bootstrap=100, linkage='ward', k=3):
    n = len(X)
    co_occurrence = np.zeros((n, n))
    
    for b in range(n_bootstrap):
        idx = np.random.choice(n, n, replace=True)
        X_boot = X[idx]
        Z = linkage(X_boot, method=linkage)
        labels = fcluster(Z, k, criterion='maxclust')
        
        # Count co-occurrences in same cluster
        for i in range(n):
            for j in range(i+1, n):
                if labels[i] == labels[j]:
                    co_occurrence[i, j] += 1
    
    return co_occurrence / n_bootstrap  # Stability matrix
```

**Interpretation**: Values close to 1 = stable cluster; close to 0.5 = unstable.

### Q18: What distance metric would you use for text clustering and why?

**Answer:** **Cosine distance** is best for text clustering.

**Why:**
- Text vectors (TF-IDF) have varying magnitudes but similar orientation for similar topics
- Cosine measures angular similarity (orientation), not magnitude
- Documents with same topic but different lengths will have high cosine similarity

```python
from scipy.cluster.hierarchy import linkage
# For text data:
Z = linkage(tfidf_matrix, method='average', metric='cosine')
```

**Other options:**
- **Jaccard**: For binary word-presence vectors
- **Euclidean**: Not recommended (magnitude dominates)

### Q19: Explain the "curse of dimensionality" in the context of hierarchical clustering.

**Answer:** In high-dimensional space, Euclidean distances between all pairs of points become similar (converge to a constant). This makes distance-based clustering meaningless because:
1. All points appear equally distant
2. The concept of "nearest neighbor" breaks down
3. Dendrogram structure becomes random

**Solutions:**
- Use cosine or correlation distance (focuses on direction, not magnitude)
- Dimensionality reduction (PCA, t-SNE) before clustering
- Feature selection to reduce dimensions

### Q20: How do you convert a correlation matrix to a distance matrix for clustering?

**Answer:** Correlation measures similarity (1 = identical, -1 = opposite). Convert to distance (0 = identical, larger = more different):

```python
import numpy as np

# Method 1: Simple conversion (most common)
dist = 1 - corr

# Method 2: Angular distance (proper metric)
dist = np.sqrt(2 * (1 - corr))

# Method 3: Acute angle distance
dist = np.arccos(np.clip(corr, -1, 1)) / np.pi

# Use for clustering
from scipy.cluster.hierarchy import linkage
Z = linkage(dist, method='average')  # Note: already a distance matrix
```

---

## Senior Level (Q21-Q25)

### Q21: Derive the Ward linkage formula and explain why it minimizes variance.

**Answer:** 

**Derivation:**

For clusters C_i and C_j with centroids μ_i and μ_j:

Within-cluster sum of squares (WCSS) for merged cluster:
```
WCSS(C_i ∪ C_j) = Σ_{x∈C_i∪C_j} ||x - μ_ij||²
```

Where μ_ij = (|C_i|μ_i + |C_j|μ_j) / (|C_i| + |C_j|)

The increase in WCSS after merging:
```
Δ = WCSS(C_i ∪ C_j) - WCSS(C_i) - WCSS(C_j)
```

After algebraic manipulation:
```
Δ = (|C_i|·|C_j|)/(|C_i|+|C_j|) × ||μ_i - μ_j||²
```

This is proportional to squared Euclidean distance between centroids, weighted by cluster sizes.

**Why it minimizes variance:** Ward always chooses the merge with smallest Δ, thus greedily minimizing the increase in total WCSS at each step.

### Q22: Discuss the trade-offs between single, complete, and average linkage in the presence of noise and outliers.

**Answer:**

| Scenario | Single | Complete | Average | Ward |
|----------|--------|----------|---------|------|
| **Noise between clusters** | Bad (chains through noise) | Good (noise doesn't bridge) | Moderate | Good |
| **Outliers in clusters** | OK (min distance ignores outliers) | Bad (max distance dominated by outliers) | Moderate | Good (variance-based) |
| **Uneven cluster densities** | Poor (chains through sparse regions) | Good (compact clusters maintained) | Moderate | Good |
| **Non-convex shapes** | Good (follows manifold) | Poor (forces convex) | Moderate | Poor (assumes convex) |

**Detailed analysis:**

**Single linkage + noise:**
```
Cluster A: ●●●     Noise: ○ ○     Cluster B: ●●●
Single linkage: A --○--○-- B (chains through noise!)
```

**Complete linkage + outliers:**
```
Cluster: ●●●●  +  outlier: × far away
Complete: d = max(●●●● to ×) = very large (outlier dominates)
```

**Ward:** Robust to both because it uses centroid-based variance, not individual point distances.

### Q23: How would you implement hierarchical clustering for 1 million data points?

**Answer:** Direct hierarchical clustering is infeasible (O(n²) memory = 1TB+ for distance matrix). Use a hybrid approach:

```python
# Step 1: Use BIRCH to reduce data
from sklearn.cluster import Birch

birch = Birch(n_clusters=1000, threshold=0.5)
birch.fit(X)
# BIRCH creates compact subclusters (CF tree)

# Step 2: Get subclusters centroids
subcluster_centers = birch.subcluster_centers_

# Step 3: Apply hierarchical clustering to centroids
from scipy.cluster.hierarchy import linkage, fcluster
Z = linkage(subcluster_centers, method='ward')

# Step 4: Assign original points to final clusters
# Use birch labels + hierarchical merge mapping
final_labels = assign_points_to_clusters(X, birch.labels_, Z)
```

**Alternative: Mini-Batch K-Means + Hierarchical**
```python
from sklearn.cluster import MiniBatchKMeans

# Reduce to 1000 centroids
km = MiniBatchKMeans(n_clusters=1000, batch_size=1000)
km.fit(X)
centroids = km.cluster_centers_

# Hierarchical on centroids
Z = linkage(centroids, method='ward')
```

### Q24: Explain how to interpret and use the inconsistency coefficient for cluster validation.

**Answer:** The inconsistency coefficient compares a merge height to the statistical distribution of merges in its subtree.

**Calculation:**
```python
from scipy.cluster.hierarchy import inconsistent

# R[i] = [mean_height, std_height, count, inconsistency]
R = inconsistent(Z, d=3)  # Look at 3 levels below each node

# Inconsistency for node i:
inconsistency = (Z[i, 2] - R[i, 0]) / (R[i, 1] + 1e-10)
```

**Interpretation:**
- **Low (< 0.8)**: Merge consistent with subtree pattern (gradual merging)
- **Moderate (0.8-2.0)**: Somewhat inconsistent
- **High (> 2.0)**: Highly inconsistent → suggests natural cluster boundary

**Usage for cutting:**
```python
# Cut where inconsistency exceeds threshold
from scipy.cluster.hierarchy import fcluster
labels = fcluster(Z, t=2.0, criterion='inconsistent')
```

**Advantage over height-based cutting:** Considers local merge patterns, not just absolute height.

### Q25: Compare hierarchical clustering to DBSCAN. When would you choose each?

**Answer:**

| Aspect | Hierarchical | DBSCAN |
|--------|--------------|--------|
| **Cluster shape** | Depends on linkage (Ward=spherical, Single=any) | Arbitrary shapes |
| **Noise handling** | All points assigned (no noise) | Identifies noise points |
| **k required** | No (cut tree anywhere) | No (uses eps, min_samples) |
| **Density-based** | No (distance-based) | Yes |
| **Scalability** | Poor (O(n²) memory) | Good (O(n log n) with index) |
| **Deterministic** | Yes | Yes |
| **Hierarchy** | Yes (dendrogram) | No |

**Choose Hierarchical when:**
- Need dendrogram for interpretation
- All points must be assigned
- Data has hierarchical structure (taxonomy)
- Small to medium dataset

**Choose DBSCAN when:**
- Clusters have arbitrary shapes
- Data has noise/outliers to exclude
- Varying densities between clusters
- Large dataset with spatial index

---

## Staff Level (Q26-Q30)

### Q26: Design a system to perform hierarchical clustering on streaming data.

**Answer:** Hierarchical clustering is inherently batch-oriented (needs full distance matrix). For streaming:

**Approach 1: Incremental BIRCH**
```python
from sklearn.cluster import Birch

# BIRCH is designed for streaming
birch = Birch(n_clusters=None, threshold=0.5)

# Process streaming data in batches
for batch in data_stream:
    birch.partial_fit(batch)  # Update CF tree incrementally
    
    # Periodically extract dendrogram from current tree state
    if should_update_dendrogram():
        subclusters = birch.subcluster_centers_
        Z = linkage(subclusters, method='ward')
        # Update visualization/dendrogram
```

**Approach 2: Sliding Window with Re-clustering**
```python
class StreamingHierarchical:
    def __init__(self, window_size=1000):
        self.window = []
        self.window_size = window_size
        self.Z = None
        
    def add_point(self, x):
        self.window.append(x)
        if len(self.window) > self.window_size:
            self.window.pop(0)
        
        # Re-cluster when window updates significantly
        if len(self.window) % 100 == 0:
            self.Z = linkage(self.window, method='ward')
```

**Approach 3: Micro-clusters + Macro-clustering**
```python
# Maintain micro-clusters (like BIRCH CF vectors)
# Periodically run hierarchical on micro-cluster centroids
# Map new points to nearest micro-cluster
```

### Q27: How would you modify hierarchical clustering to handle mixed data types (numerical, categorical, ordinal)?

**Answer:** Use **Gower distance** which handles mixed data types:

```python
def gower_distance(x, y, feature_types):
    """
    Compute Gower distance for mixed data.
    
    feature_types: list of 'num', 'cat', or 'ord'
    """
    n_features = len(x)
    total_dist = 0
    
    for i in range(n_features):
        if feature_types[i] == 'num':
            # Normalize numerical: |x - y| / range
            dist = abs(x[i] - y[i]) / numerical_range[i]
        elif feature_types[i] == 'cat':
            # Categorical: 0 if same, 1 if different
            dist = 0 if x[i] == y[i] else 1
        elif feature_types[i] == 'ord':
            # Ordinal: normalized rank difference
            dist = abs(rank[x[i]] - rank[y[i]]) / num_categories
        
        total_dist += dist
    
    return total_dist / n_features  # Average over features
```

**Alternative: Separate distance matrices**
```python
# Compute separate distances for each type
dist_num = pdist(X_numerical, metric='euclidean')
dist_cat = pdist(X_categorical, metric='jaccard')

# Combine with weights
dist_combined = α * dist_num + (1-α) * dist_cat

# Use with hierarchical clustering
Z = linkage(dist_combined, method='average')  # Precomputed
```

**Implementation with scipy:**
```python
from scipy.cluster.hierarchy import linkage
from sklearn.metrics import pairwise_distances

# For mixed data, compute custom distance matrix
D = pairwise_distances(X, metric=gower_distance_function)
Z = linkage(D, method='average')  # Use precomputed matrix
```

### Q28: Discuss the theoretical guarantees of hierarchical clustering. When does it recover the true underlying clusters?

**Answer:** Hierarchical clustering has limited theoretical guarantees compared to K-Means or GMM.

**Dasgupta's Cost Function (2002):**
For a dendrogram, define cost as:
```
Cost(Z) = Σ_{i<j} (1 / (|C_i|·|C_j|)) · d(C_i, C_j)
```
Minimizing this cost recovers ground-truth clusters under certain conditions.

**Recoverability Conditions:**

1. **Well-separated clusters**: Distance between clusters >> within-cluster distances
   - With Ward: Recovers if gap > some threshold
   - With single: More sensitive to bridging points

2. **Linkage-dependent**:
   - **Single linkage**: Recovers connected components (if using connectivity graph)
   - **Complete linkage**: Recovers if inter-cluster distance > 2× max intra-cluster distance
   - **Ward**: Recovers if clusters are spherical and well-separated

3. **The "chaining" problem**: Single linkage fails when clusters are connected by a chain of points, even if clusters are well-separated in density.

**Theorem (Hartigan 1981):** For complete linkage, if the minimal inter-cluster distance is greater than the maximal intra-cluster distance, the algorithm correctly recovers the clusters.

**Practical note:** In practice, hierarchical clustering is less robust than K-Means or EM for recovery because it's greedy (early poor merges can't be undone).

### Q29: How would you extend hierarchical clustering to semi-supervised learning with must-link and cannot-link constraints?

**Answer:** Constraints modify the merging process:

**Approach 1: Constraint-aware merging**
```python
def constrained_linkage(X, must_link=[], cannot_link=[]):
    n = len(X)
    # Initialize distance matrix
    D = pdist(X)
    
    # Set distances based on constraints
    for (i, j) in must_link:
        D[i, j] = 0  # Force merge as soon as possible
    
    for (i, j) in cannot_link:
        D[i, j] = float('inf')  # Prevent merge
    
    # Proceed with standard hierarchical, respecting constraints
    Z = linkage(D, method='average')
    return Z
```

**Approach 2: Seeded Hierarchical Clustering**
```python
# Must-link: merge constrained pairs first (before algorithm starts)
def merge_constrained_pairs(X, must_link):
    clusters = {i: [i] for i in range(len(X))}
    
    for (i, j) in must_link:
        # Merge clusters containing i and j
        ci = find_cluster(clusters, i)
        cj = find_cluster(clusters, j)
        clusters[ci].extend(clusters[cj])
        del clusters[cj]
    
    # Proceed with hierarchical on merged super-clusters
    return clusters
```

**Approach 3: Modify linkage criteria**
```python
def constrained_single_linkage(X, constraints):
    # During merge selection, skip pairs with cannot-link
    # Prioritize pairs with must-link
    
    while num_clusters > 1:
        # Find minimum distance pair
        i, j = find_min_pair(D)
        
        # Check constraints
        if (i, j) in cannot_link:
            D[i, j] = float('inf')  # Invalidate this merge
            continue
        
        # Perform merge
        merge(i, j)
```

**Evaluation:** Measure constraint satisfaction rate (should be 100% for must-link, 0 violations for cannot-link).

### Q30: Design a distributed hierarchical clustering algorithm for petabyte-scale data.

**Answer:** For petabyte-scale, use a partitioned approach with MapReduce/Spark:

**Algorithm: Divide-and-Conquer Hierarchical**

```python
# Step 1: Partition data across nodes (Map)
def partition_data(X, n_partitions):
    # Partition data into manageable chunks
    return np.array_split(X, n_partitions)

# Step 2: Cluster each partition (Map)
def cluster_partition(partition_data):
    # Run hierarchical on each partition
    Z = linkage(partition_data, method='ward')
    labels = fcluster(Z, k='maxclust')
    
    # Return centroids of each cluster in partition
    centroids = compute_cluster_centroids(partition_data, labels)
    return centroids

# Step 3: Merge centroids hierarchically (Reduce)
def merge_centroids(all_centroids):
    # Combine all centroids from partitions
    combined = np.vstack(all_centroids)
    
    # Run hierarchical on centroids
    Z = linkage(combined, method='ward')
    return Z

# Step 4: Assign original points to final clusters
def assign_points(X, centroids, Z, k):
    # Cut dendrogram at level k
    centroid_labels = fcluster(Z, k, criterion='maxclust')
    
    # For each original point, find nearest centroid
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(centroids)
    
    distances, indices = nn.kneighbors(X)
    return centroid_labels[indices.flatten()]

# Distributed execution (pseudo-code with Spark):
# partitions = sc.parallelize(X, numSlices=1000)
# centroids = partitions.map(cluster_partition).collect()
# Z = merge_centroids(centroids)
```

**Alternative: BIRCH with distributed CF trees**
```python
# Each node builds local CF tree (Birch)
# Merge CF trees across nodes
# Build global dendrogram from merged CF tree
```

**Considerations:**
- Communication cost: Minimize data transfer between nodes
- Load balancing: Ensure partitions are roughly equal size
- Fault tolerance: Checkpoint intermediate results
- Approximation: Exact hierarchical may be impossible; use sampling or summarization

---

## Summary: Question Difficulty Mapping

| Level | Question Focus | What to Emphasize |
|-------|---------------|-------------------|
| **Junior** | Basic concepts, definitions, simple applications | Know linkage types, read dendrogram, basic Python |
| **Mid** | Trade-offs, implementation details, practical usage | When to use what, handle edge cases, metrics |
| **Senior** | Deep understanding, derivation, system design | Derivations, scalability solutions, algorithm design |
| **Staff** | Novel applications, theoretical guarantees, distributed systems | Research-level knowledge, constraints, massive scale |

## Quick Reference: Key Formulas

```
Single Linkage:    d(C_i, C_j) = min_{x∈C_i, y∈C_j} d(x, y)
Complete Linkage:  d(C_i, C_j) = max_{x∈C_i, y∈C_j} d(x, y)
Average Linkage:   d(C_i, C_j) = mean_{x∈C_i, y∈C_j} d(x, y)
Ward's Method:     d(C_i, C_j) = (|C_i|·|C_j|)/(|C_i|+|C_j|) × ||μ_i-μ_j||²

Cophenetic Correlation: corr(original_distances, cophenetic_distances)
Inconsistency: (height - μ_subtree) / σ_subtree

Complexity: O(n³) naive, O(n² log n) optimized, O(n²) memory
```
