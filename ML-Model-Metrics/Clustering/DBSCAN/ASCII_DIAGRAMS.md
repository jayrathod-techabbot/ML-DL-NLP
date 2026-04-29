# DBSCAN ASCII Diagrams and Visual Explanations

## ε-Neighborhood of a Core Point

```
    • • • • • • • •
  • • •   • •   • •
• •   • • C • • • •   ← C = Core Point (min_samples=5, ε=radius)
• •   • • • • • • •
  • •   • •   • •
    • • • • • • • •
```

All points within distance ε from C are its neighbors. If at least min_samples points (including C) are in this neighborhood, C is a core point.

## Reachability Diagram (Direct/Density Reachability)

```
A───B───C───D───E───F   ← Points in 2D space
    ↑   ↑   ↑
    |   |   |
    ε   ε   ε   ← ε-neighborhoods

Directly reachable: B from A if dist(A,B) ≤ ε and A is core point
Density-reachable: F from A if there's a chain A→B→C→D→E→F where each step is directly reachable
```

## Cluster Formation from Core Points

```
Step 1: Find all core points
• •   • • •   • •   ← • = Points, C = Core points
• C •   • • •   C •
• • •   • • •   • •

Step 2: Form clusters from density-connected core points
Cluster 1:    Cluster 2:
• •   • • •       • •
• C •   • • •     C •
• • •   • • •       • •

Step 3: Assign border points
• •   • • •   • •   ← B = Border points
• C B   B • B   C B
• • B   • • B   • •

Step 4: Label remaining as noise
• •   • • •   • •   ← N = Noise points
• C B   N • B   C B
• • B   • • B   • •
    N           N
```

## Border Points vs. Noise

```
Core point (C): Has ≥ min_samples neighbors within ε
Border point (B): < min_samples neighbors, but within ε of a core point
Noise point (N): < min_samples neighbors, and NOT within ε of any core point

Example (min_samples=4, ε=radius):

    • • • • •
  • •   • • •
• • C • • • •   ← C has 5 neighbors (including itself) → Core
• • • B • • •   ← B has 2 neighbors, but within ε of C → Border
  • • N • •     ← N has 1 neighbor, not within ε of any core → Noise
    • • • • •
```

## Varying Density Problem Illustration

```
High density cluster:      Low density cluster:
• • • • • • • • • •        •       •
• • • • • • • • • •        •       •
• • • • • • • • • •   →    •       •   ← Same ε and min_samples
• • • • • • • • • •        •       •
• • • • • • • • • •        •       •

With ε and min_samples tuned for high density:
- Low density points become noise (not enough neighbors within ε)

With ε and min_samples tuned for low density:
- High density cluster may be fragmented or merged with nearby clusters
```

## Effect of ε (Too Small → Many Noise; Too Large → Merge Clusters)

```
Dataset: Two dense clusters separated by medium density area

Small ε (ε₁):
• • • • •   • • • • •   ← Many points classified as noise (N)
• • • • •   • • • • •
• • N N N   N N N N N
• • • • •   • • • • •
• • • • •   • • • • •

Medium ε (ε₂):
• • • • •   • • • • •   ← Two distinct clusters (C1, C2)
• • • • •   • • • • •
• • C C C   C C C C C
• • • • •   • • • • •
• • • • •   • • • • •

Large ε (ε₃):
• • • • • • • • • • •   ← One merged cluster (C)
• • • • • • • • • • •
• • C C C C C C C C C C
• • • • • • • • • • •
• • • • • • • • • • •
```

## Cluster Shape Demonstration (Non-Convex)

```
DBSCAN can find non-convex/arbitrary shaped clusters that K-means cannot:

Crescent shape:
    • • • • • • • •
  • •             • •
• •               • •
• •       • •     • •   ← DBSCAN finds this as one cluster
• •       • •     • •
• •               • •
  • •             • •
    • • • • • • • •

K-means with k=1 would find centroid in empty center and give poor results.
K-means with k=2 would arbitrarily split the crescent.
```

## Reachability Plot (for OPTICS)

```
Reachability distance
    ^
    |                   _____
    |                  /     \   ← Valleys = clusters
    |       _____    /       \   
    |      /     \__/         \__
    |_____/                          --> Points ordered by processing
        ^     ^     ^
       Cluster1 Cluster2 Noise
```

In OPTICS (Ordering Points To Identify Clustering Structure), points are ordered such that spatially close points become neighbors in the ordering. The reachability plot shows the reachability distance of each point to its predecessors. Valleys (local minima) correspond to clusters.

## Density Connectivity Illustration

```
Directly density-reachable:   A → B if B in ε-neighborhood of A AND A is core point
Density-reachable:            A → C if there's a chain A→B1→B2→...→Bn→C where each step is directly density-reachable
Density-connected:            A ↔ B if both are density-reachable from some core point O

Example:
    • • • • •
  • • A • • •
• • • • • • •   ← A is core point (has enough neighbors)
• • B • C • •   ← B is directly density-reachable from A
• • • • • • •   ← C is density-reachable from A via B
  • • D • • •   ← D is NOT density-reachable from A (separated by low density)
    • • • • •
```

## Parameter Space Visualization

```
Effect of varying ε and min_samples:

min_samples
    ↑
    |    Many clusters, much noise
5   |    ●●●●●●●●●●●●●●●
    |    ●●●●●●●●●●●●●●●
    |    ●●●●●●●●●●●●●●●
    |    ●●●●●●●●●●●●●●●
2   |    ●●●●●●●●●●●●●●●
    +------------------→ ε
      Small          Large
      
Interpretation:
- Small ε, small min_samples: Many tiny clusters, much noise
- Large ε, small min_samples: Few large clusters, merging
- Small ε, large min_samples: Most points noise
- Large ε, large min_samples: One large cluster or all noise
```
