# K-Nearest Neighbors (KNN) - ASCII Diagrams

## Voronoi Diagram Illustration

Each training point defines a region (Voronoi cell) where all points within are closest to that training point.

```
      Voronoi Diagram for k=1 (Voronoi Tessellation)

    y
    ^
    |    A        B
    |     ●        ●
    |      \      /
    |       \    /      C
    |        \  /       ●
    |   ------●-------   |
    |        /  \        |
    |       /    \       |
    |      /      \      |
    |     ●        ●     |
    |    D        E      |
    |
    +---------------------> x

Voronoi cells (approximate):
    ┌────────┬────────┐
    │   A    │   B    │
    ├────────┼────────┤
    │   D    │   E    │
    └────────┴────────┘
         C spans boundary
```

## Decision Boundary Examples by k Value

### k = 1 (Highly Complex, Overfitting)

```
Decision Boundary for k=1:

    0 0 0 0 1 1 1 1
    0 0 0 1 1 1 1 1
    0 0 1 1 1 1 1 1
    0 1 1 1 1 1 1 1
    1 1 1 1 1 0 0 0
    1 1 1 1 0 0 0 0
    1 1 1 0 0 0 0 0
    1 1 0 0 0 0 0 0

● = Decision boundary (every point is its own region)
- Highly irregular, captures all noise
- Each training point creates its own region
```

### k = 3 (Moderate Smoothness)

```
Decision Boundary for k=3:

    0 0 0 0 0 1 1 1
    0 0 0 0 1 1 1 1
    0 0 0 1 1 1 1 1
    0 0 1 1 1 1 1 0
    0 1 1 1 1 1 0 0
    1 1 1 1 1 0 0 0
    1 1 1 1 0 0 0 0
    1 1 1 0 0 0 0 0

● = Smoother boundary
- Small neighborhoods smooth local noise
- Still captures main patterns
```

### k = 10 (Very Smooth, Potential Underfitting)

```
Decision Boundary for k=10:

    0 0 0 0 0 0 1 1
    0 0 0 0 0 1 1 1
    0 0 0 0 1 1 1 1
    0 0 0 1 1 1 1 1
    0 0 1 1 1 1 1 1
    0 1 1 1 1 1 1 0
    1 1 1 1 1 1 0 0
    1 1 1 1 1 0 0 0

● = Very smooth boundary
- Large neighborhoods average over wide regions
- May miss fine-grained patterns
```

## Distance Calculation Visualization

### Euclidean vs Manhattan Distance

```
Grid representation (2D):

    y
    ^
    |   S        T
    |   ●        ●
    |   |＼      /|
    |   | ＼    / |
    |   |    ●/   |
    |   |   P     |
    |   |   |     |
    |   |   |     |
    +---+---+-----+--> x

S = (1, 4), P = (3, 2), T = (5, 4)

Euclidean: d(S,P) = √((3-1)² + (2-4)²) = √(4+4) = √8 ≈ 2.83
Manhattan: d(S,P) = |3-1| + |2-4| = 2 + 2 = 4

Path visualization (Manhattan - grid aligned):
S → → → P
  ↓ ↓
  → → P

Path visualization (Euclidean - straight line):
S ●---------●
    ＼     
      ＼   
        ● P
```

## Weighted Voting Schematic

```
Weighted KNN Voting Example:

Query point Q needs classification (● = Q, o = neighbors)

         o(Class A, d=1.0)
              ↑
              | weight = 1/1.0 = 1.00
              |
    o(Class B, d=2.0)---● Q ---o(Class A, d=1.5)
              |           |          |
              | weight =  | weight = |
              | 1/2.0=0.50| 1/1.5=0.67
              |
              o(Class B, d=3.0)
           weight = 1/3.0 = 0.33

Class A total weight: 1.00 + 0.67 = 1.67
Class B total weight: 0.50 + 0.33 = 0.83

Prediction: Class A wins (higher weighted vote)
```

## High-Dimensional Space Sparsity (Curse of Dimensionality)

```
2D Space (Dense):               3D Space (Sparser):

+-----------+                  +-----------+
| ●  ●      |                 / ●   ●    /
|     ●  ●  |                /  ●    ●  /
|  ●     ●  |               / ●     ●  /
|     ●  ●  |              +-----------+
+-----------+             Depth increases
                           sparsity

100D Space (Extremely Sparse):

    ●         ●
                    ●
        ●
                            ●
    ●
                            ●
                ●
                        ●

Points appear randomly scattered
All pairwise distances ≈ similar
Volume grows exponentially: V = r^D
```

## Euclidean vs Manhattan Distance Grids

### Euclidean Distance (Straight-line, L2)

```
Grid with Euclidean distances from origin (0,0):

    3|  3.2  3.0  3.2  3.6
    2|  2.2  2.0  2.2  2.8
    1|  1.4  1.0  1.4  2.2
    0|  1.0  0.0  1.0  2.0
     +---------------------
       0    1    2    3

Distance = √(x² + y²)
Diagonal moves allowed (shortest path)
```

### Manhattan Distance (Grid-path, L1)

```
Grid with Manhattan distances from origin (0,0):

    3|   3    4    5    6
    2|   2    3    4    5
    1|   1    2    3    4
    0|   0    1    2    3
     +---------------------
       0    1    2    3

Distance = |x| + |y|
Only horizontal/vertical moves (city block)
```

## KNN Algorithm Flow Diagram

```
        Training Data (X, y)
                |
                v
         [Store all points]
                |
                v
    ┌───────────────────────┐
    |   Prediction Query    |
    └───────────┬───────────┘
                |
                v
    ┌───────────────────────┐
    | Compute distances to   |
    | all training points    |
    └───────────┬───────────┘
                |
                v
    ┌───────────────────────┐
    | Sort by distance,      |
    | select k nearest       |
    └───────────┬───────────┘
                |
                v
    ┌───────────────────────┐
    | Majority vote (or      |
    | weighted vote)         |
    └───────────┬───────────┘
                |
                v
           [Prediction]
```

## Neighborhood Visualization

```
2D Feature Space with Query Point:

    y
    ^
    |     ×    ×        × = Training points (Class 0)
    |            ×      ● = Query point
    |   ×    ●           ○ = Training points (Class 1)
    |          ×         k = 3 nearest neighbors circled
    |   ○      ×        [ ]
    |      ○      ○
    |   ○    [  ●  ] ○
    |         ×  ×   ○
    |   ○  ○        ○
    +---------------------> x

k=3 neighborhood:
    2 neighbors from Class 1 (○)
    1 neighbor from Class 0 (×)
    Prediction: Class 1
```
