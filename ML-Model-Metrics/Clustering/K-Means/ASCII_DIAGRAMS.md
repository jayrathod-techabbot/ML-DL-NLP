# ASCII Diagrams for K-Means Clustering

## Lloyd's Algorithm Iteration (Assignment → Update)

```
Iteration t:
Step 1: Assignment
  For each point x_j, assign to nearest centroid μ_i:
      C_i = { x_j : ||x_j - μ_i||^2 is min over i }

Step 2: Update
  For each cluster i, update centroid as mean of points:
      μ_i = (1/|C_i|) * sum_{x_j in C_i} x_j

Repeat until convergence (no change in assignments or centroids).
```

## Centroid Update Step

```
Before update:
  Cluster C_i has points: {p1, p2, p3}
  Current centroid: μ_i_old

After update:
  μ_i_new = (p1 + p2 + p3) / 3
```

## Elbow Curve (Inertia vs. k)

```
Inertia (SSE)
  ^
  |     *
  |    *
  |   *
  |  *
  | *
  |*___________> k
    1  2  3  4  5
```

*Note: The "elbow" is where the curve bends, indicating diminishing returns.*

## Silhouette Plot for Optimal k

```
Silhouette Coefficient
  ^
1 |                   *****
  |                  *     *
  |                 *       *
0.5|                *         *
  |               *           *
  |              *             *
0 +-----------------------------> k
   1   2   3   4   5   6   7
```

*Optimal k is where the average silhouette width is highest.*

## Cluster Assignment Boundaries (Voronoi Diagram)

```
2D Feature Space
y ^
  |     .       .       .
  |    . .     . .     . .
  |   .   .   .   .   .   .
  |  .     . .     . .     .
  | .  Cluster1  Cluster2  Cluster3
  |...............................> x
```

*Each region (Voronoi cell) contains points closer to its centroid than to any other.*

## Effect of Bad Initialization (Local Minima)

```
Good Initialization (k-means++):
  Centroids well spread → converges to good clustering.

Bad Initialization (random):
  Centroids too close → may converge to suboptimal clustering with high inertia.
```

## Cluster Convergence Visualization

```
Iteration 0: Centroids randomly placed
Iteration 1: Points assigned, centroids updated
Iteration 2: Assignments refine, centroids move
...
Iteration n: No change → converged.
```

## Example with Spherical vs Non-Spherical Clusters

```
Spherical Clusters (K-means works well):
  Clusters are round and isotropic.

Non-Spherical Clusters (K-means struggles):
  Example: Two crescent moons or concentric circles.
  K-means will force spherical boundaries, mixing classes.
```

---
*Last updated: 2026-04-24*