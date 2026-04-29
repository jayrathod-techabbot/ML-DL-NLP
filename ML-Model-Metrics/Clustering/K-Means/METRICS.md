# K-Means Clustering Metrics

## Within-Cluster Sum of Squares (Inertia)
- **Definition**: Sum of squared distances between each point and its assigned cluster centroid.
- **Formula**: \( \text{Inertia} = \sum_{i=1}^{k} \sum_{x \in C_i} \| x - \mu_i \|^2 \)
- **Interpretation**: Lower values indicate tighter clusters. Used as the objective function to minimize.
- **Limitations**: Not normalized; increases with number of clusters and dimensionality.

## Convergence Criterion
- **Typical Conditions**:
  1. No change in cluster assignments between iterations.
  2. Change in inertia falls below a threshold (e.g., \( 10^{-4} \)).
  3. Maximum number of iterations reached.
- **Guarantee**: Lloyd's algorithm converges to a local optimum in finite steps.

## SSE Elbow Method
- **Procedure**: Plot inertia (SSE) against number of clusters \( k \).
- **Elbow Point**: \( k \) where inertia decrease slows significantly (point of diminishing returns).
- **Limitations**: Subjective; may not be clear if curve is smooth.

## Initialization Methods
### Random Initialization
- **Process**: Choose \( k \) random data points as initial centroids.
- **Drawbacks**: High variance; prone to poor local minima.

### K-Means++
- **Process**:
  1. Choose first centroid uniformly at random.
  2. For each subsequent centroid, choose point \( x \) with probability \( \frac{D(x)^2}{\sum_{x} D(x)^2} \), where \( D(x) \) is distance to nearest existing centroid.
  3. Repeat until \( k \) centroids chosen.
- **Advantages**: Provides theoretical guarantee on solution quality (\( O(\log k) \)-approximation); reduces empty clusters.

## Distance Metric: Euclidean Only
- **Reason**: K-means minimizes squared Euclidean distance; centroid update (mean) is optimal for this metric.
- **Non-Euclidean Metrics**: Break the mean optimality property; require variants like K-medoids.

## Objective Function
- **Formal**: Minimize \( J = \sum_{i=1}^{k} \sum_{x \in C_i} \| x - \mu_i \|^2 \)
- **Relation to Inertia**: Inertia is exactly \( J \).

## Relationship to Silhouette Score
- **Silhouette**: Measures cohesion vs. separation for each point.
- **Connection**: Low inertia often correlates with high silhouette, but not always (silhouette considers inter-cluster distances).
- **Use**: Silhouette can validate clusters found by minimizing inertia.

## When K-Means Assumptions Hold
- **Assumptions**:
  1. Clusters are spherical (isotropic) in feature space.
  2. Clusters have similar size and density.
  3. No overlapping clusters.
- **Validity**: Works well when data naturally forms compact, convex clusters.

## Effect of k on Metrics
- **Inertia**: Monotonically decreasing as \( k \) increases (trivial minimum at \( k = n \)).
- **Silhouette**: Typically peaks at optimal \( k \); decreases for too large/small \( k \).
- **Gap Statistic**: Compares observed inertia to reference distribution.

## Evaluation with Ground Truth Labels
- **Adjusted Rand Index (ARI)**: Measures similarity between clusterings, adjusted for chance.
- **Normalized Mutual Information (NMI)**: Information-theoretic measure of shared information.
- **V-Measure**: Harmonic mean of homogeneity and completeness.
- **Range**: [0, 1]; higher indicates better match to true labels.

---
*Last updated: 2026-04-24*