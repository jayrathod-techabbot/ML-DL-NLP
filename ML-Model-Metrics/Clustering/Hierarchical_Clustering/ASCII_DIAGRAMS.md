# Hierarchical Clustering (Agglomerative) - ASCII Diagrams

## Table of Contents
- [Dendrogram Building Process](#dendrogram-building-process)
- [Linkage Types Visualized](#linkage-types-visualized)
- [Dendrogram Cut at Height → k Clusters](#dendrogram-cut-at-height--k-clusters)
- [Cophenetic Distance Calculation](#cophenetic-distance-calculation)
- [Example: 5 Points Merging Step-by-Step](#example-5-points-merging-step-by-step)
- [Heatmap with Dendrogram Reordering](#heatmap-with-dendrogram-reordering)
- [Cluster Tree Inversion](#cluster-tree-inversion)

---

## Dendrogram Building Process

### Agglomerative Merging Visualization

Starting with n individual points, each merge reduces cluster count by 1:

```
Initial: 5 points (5 clusters)
  |
  |  ●   ●   ●   ●   ●
  |  A   B   C   D   E
  |____________________

Step 1: Merge closest pair (C, D) at height 2.0
  |
  |  ●   ●   +---+   ●
  |  A   B   | C D |  E
  |          +---+
  |____________________

Step 2: Merge next closest (A, B) at height 3.5
  |
  |  +---+   +---+   ●
  |  | A B | | C D |  E
  |  +---+   +---+
  |____________________

Step 3: Merge (AB, CD) at height 5.0
  |
  |  +-------+       ●
  |  | A B C D |      E
  |  +-------+
  |____________________

Step 4: Merge ((AB,CD), E) at height 8.0
  |
  |  +-----------+
  |  | A B C D E |
  |  +-----------+
  |____________________
```

### General Process Flowchart

```
                    ┌─────────────────┐
                    │  n points (n    │
                    │  clusters)      │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ Compute all     │
                    │ pairwise        │
                    │ distances       │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ Find closest    │
                    │ pair of         │
                    │ clusters        │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ Merge the two   │
                    │ clusters        │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ Update distance │
                    │ matrix using    │
                    │ linkage rule   │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ More than 1     │──Yes──► Loop back
                    │ cluster?        │
                    └────────┬────────┘
                             │No
                             ▼
                    ┌─────────────────┐
                    │ Complete        │
                    │ dendrogram      │
                    └─────────────────┘
```

---

## Linkage Types Visualized

### Single Linkage (Nearest Neighbor)

```
Points: A, B, C, D arranged linearly

    A ●--------● B ●--------● C ●--------● D
       2.0        2.0        2.0

Single Linkage merges:
1. A-B (distance 2.0) ────────┐
2. (AB)-C (min dist = 2.0) ───┤  (B to C = 2.0, so AB to C = 2.0)
3. (ABC)-D (min dist = 2.0) ──┘

Dendrogram:
  ^
  |                                +-----------+
  |                               /             \
  |                      +-------+               +-------+
  |                     /         \             /         \
  |                +---+           +---+       +---+       +---+
  |               /                 \           /           \
  +--------------+                   +---------+             +--->
     A    B    C    D              (ABC)        D           (ABCD)

Key: Chaining effect - each merge at roughly same height
```

### Complete Linkage (Farthest Neighbor)

```
Same points: A, B, C, D arranged linearly

    A ●--------● B ●--------● C ●--------● D
       2.0        2.0        2.0

Complete Linkage merges:
1. A-B (distance 2.0) ────────┐
2. C-D (distance 2.0) ────────┤
3. (AB)-(CD) (max dist = 4.0) ┘  (B to C = 2.0, but A to C = 4.0, so AB to CD = 4.0)

Dendrogram:
  ^
  |                      +---------------------+
  |                     /                       \
  |            +-------+                         +-------+
  |           /         \                       /         \
  |      +---+           +---+             +---+           +---+
  |     /                   \           /                   \
  +----+                     +---------+                     +--->
    A    B                 C    D                       (AB)  (CD)

Key: Merge height jumps when clusters are far apart
```

### Average Linkage (UPGMA)

```
Points: A(0), B(2), C(5), D(9) on line

    A ●--● B ●----● C ●----● D
       2    3       4

Average Linkage merges:
1. A-B (avg = 2.0) ─────────┐
2. C-D (avg = 4.0) ─────────┤
3. (AB)-(CD):
   Distances: A to C=5, A to D=9, B to C=3, B to D=7
   Average = (5+9+3+7)/4 = 6.0

Dendrogram:
  ^
  |                    +---------------+
  |                   /                 \
  |          +-------+                   +-------+
  |         /         \                 /         \
  |    +---+           +---+       +---+           +---+
  |   /                   \       /                   \
  +--+                     +-----+                     +--->
    A  B                  C  D                     (AB) (CD)

Key: Middle ground between single and complete
```

### Ward's Method (Minimum Variance)

```
Points: A(0,0), B(1,0), C(3,0), D(4,1)

     D(4,1)
        ●
        
                
    A(0,0) ●----● B(1,0) ---------● C(3,0)

Ward merges to minimize variance increase:
1. A-B: variance increase = small (near each other)
2. (AB)-C or C-D?
   - (AB) centroid = (0.5, 0), C = (3, 0)
     Ward distance = (2×1)/(2+1) × ||(0.5,0)-(3,0)||² = 2/3 × 6.25 = 4.17
   - C-D: C=(3,0), D=(4,1)
     Ward distance = (1×1)/(1+1) × ||(3,0)-(4,1)||² = 0.5 × 2 = 1.0
   
   So merge C-D first (lower variance increase)!

Dendrogram:
  ^
  |                  +-------------------+
  |                 /                     \
  |        +-------+                       +-------+
  |       /         \                     /         \
  |  +---+           +---+           +---+           +---+
  | /                     \         /                   \
  +                       +-------+                     +--->
   A   B                  C   D                       (AB) (CD)

Key: Prioritizes merges that increase variance least
```

---

## Dendrogram Cut at Height → k Clusters

### Visual Example

```
Full Dendrogram (height axis on left):

  ^
  |                    +-------+
  |                   /         \           ← Cut here for k=2
  |              +---+           +---+
  |             /     ↑               \
  |        +---+      ↑ Cut at h=5     +---+
  |       /    ↑      ↑                     \
  |   +--+     ↑      ↑                     +--+
  |  /   ↑     ↑      ↑                         \
  +--+---+-----+------+---------------------------+--->
     A   B     C      D   E   F   G   H   I   J

Cut at height h=5:
  - Horizontal line at height 5
  - Count vertical lines intersecting → 4 clusters
  
Result: k=4 clusters
  Cluster 1: {A, B}
  Cluster 2: {C}
  Cluster 3: {D, E, F}
  Cluster 4: {G, H, I, J}
```

### Multiple Cuts Example

```
Dendrogram with cut lines:

  ^
  |           +-----+       +-----+
  |          /       \     /       \    ← Cut 3 (h=7): k=3
  |    +----+         +---+         +----+
  |   /  ↑              ↑                \
  |  +   ↑    +---------+------+          +
  | /    ↑   /                \          /
  +      ↑  +                  +--------+
  |      ↑
  |      ↑ Cut 1 (h=2): k=6
  |
  | Cut 2 (h=4): k=4
  |
  +--+----+----+----+----+----+----+----+---->
     A    B    C    D    E    F    G    H

Cut heights and resulting k:
  h=2  → k=6 clusters: {A},{B},{C},{D},{E},{F,G,H}
  h=4  → k=4 clusters: {A,B},{C},{D},{E,F,G,H}
  h=7  → k=3 clusters: {A,B},{C,D},{E,F,G,H}
  h=10 → k=2 clusters: {A,B,C,D},{E,F,G,H}
  h=15 → k=1 cluster:  {A,B,C,D,E,F,G,H}
```

### Cut for Specific k

```
Finding cut height for k=3:

  ^
  |              +---------+
  |             /           \       
  |        +---+             +---+   
  |       /                     \    
  |   +--+                        +--+
  |  /                              \
  +-----------------------------------+-->
     A   B   C   D   E   F   G   H

To get k=3:
1. Start from top (1 cluster)
2. Move down until exactly 3 vertical lines
3. Cut height = h where branches split to give 3 clusters

Result:
  Cluster 1: {A, B, C}
  Cluster 2: {D, E}
  Cluster 3: {F, G, H}
```

---

## Cophenetic Distance Calculation

### Definition Visualization

```
Dendrogram with points A, B, C, D:

  ^
  |              +-------+
  |             /         \         ← D and C merge at height 4
  |        +---+           +---+    ← A and B merge at height 3
  |       /     \               \
  |   +--+       +--+        +--+
  |  /              \      /    
  +--+--------------+----+-------->
     A  B        C    D

Cophenetic distances (height when merged):
  coph(A,B) = 3.0  (merged at height 3)
  coph(C,D) = 4.0  (merged at height 4)
  coph(A,C) = 6.0  (A's cluster merges with C at height 6)
  coph(A,D) = 6.0  (same merge as A-C)
  coph(B,C) = 6.0
  coph(B,D) = 6.0
```

### Cophenetic Correlation Calculation

```
Step 1: Original pairwise distances (Euclidean)

      A    B    C    D
  A  [0.0, 2.0, 5.0, 6.0]
  B  [2.0, 0.0, 4.0, 5.0]
  C  [5.0, 4.0, 0.0, 3.0]
  D  [6.0, 5.0, 3.0, 0.0]

  Flattened U vector:
  U = [2.0, 5.0, 6.0, 4.0, 5.0, 3.0]
      (A,B)(A,C)(A,D)(B,C)(B,D)(C,D)

Step 2: Cophenetic distances from dendrogram

  From dendrogram heights:
  coph(A,B) = 3.0
  coph(A,C) = 6.0
  coph(A,D) = 6.0
  coph(B,C) = 6.0
  coph(B,D) = 6.0
  coph(C,D) = 4.0

  Flattened V vector:
  V = [3.0, 6.0, 6.0, 6.0, 6.0, 4.0]
      (A,B)(A,C)(A,D)(B,C)(B,D)(C,D)

Step 3: Correlation between U and V

  U = [2.0, 5.0, 6.0, 4.0, 5.0, 3.0]
  V = [3.0, 6.0, 6.0, 6.0, 6.0, 4.0]

  CPCC = corr(U, V) = 0.82 (example value)

Interpretation: 0.82 = good preservation of original distances
```

### Cophenetic Distance Matrix Visualization

```
Original distance matrix vs Cophenetic distance matrix:

Original (Euclidean):           Cophenetic (from tree):
     A    B    C    D               A    B    C    D
A  [ 0,   2,   5,   6  ]      A  [ 0,   3,   6,   6  ]
B  [ 2,   0,   4,   5  ]      B  [ 3,   0,   6,   6  ]
C  [ 5,   4,   0,   3  ]      C  [ 6,   6,   0,   4  ]
D  [ 6,   5,   3,   0  ]      D  [ 6,   6,   4,   0  ]

Differences (Original - Cophenetic):
     A    B    C    D
A  [ 0,  -1,  -1,   0  ]
B  [ -1,  0,  -2,  -1  ]
C  [ -1, -2,   0,  -1  ]
D  [  0, -1,  -1,   0  ]

Negative values: Cophenetic distances overestimate (tree shows points as farther apart than they are)
Positive values: Cophenetic distances underestimate
```

---

## Example: 5 Points Merging Step-by-Step

### Dataset

```
5 points in 2D space:

  y
  ^
  |  D(4,5)    E(6,5)
  |    ●         ●
  |
  |
  |  A(1,1)  B(2,1)  C(3,1)
  |    ●       ●        ●
  |
  +----------------------------> x
  0   1   2   3   4   5   6
```

Coordinates:
- A = (1, 1)
- B = (2, 1)
- C = (3, 1)
- D = (4, 5)
- E = (6, 5)

### Step 0: Initial Distance Matrix (Euclidean)

```
      A      B      C      D      E
A  [  0,   1.00,  2.00,  4.12,  6.08  ]
B  [1.00,   0,    1.00,  3.61,  5.66  ]
C  [2.00,  1.00,   0,    2.83,  5.00  ]
D  [4.12,  3.61,  2.83,   0,    2.00  ]
E  [6.08,  5.66,  5.00,  2.00,    0   ]

Using Single Linkage (nearest neighbor)
```

### Step 1: Find Minimum Distance

Minimum = 1.00 (A-B and B-C ties)

Merge A and B (first occurrence):

```
Merge: A + B → Cluster AB
New cluster centroid (for display): ((1+2)/2, (1+1)/2) = (1.5, 1)
```

Updated clusters: {AB}, {C}, {D}, {E} (4 clusters)

### Step 2: Update Distance Matrix (Single Linkage)

Distance from AB to other clusters = min(dist to A, dist to B):

```
AB to C: min(A-C=2.00, B-C=1.00) = 1.00
AB to D: min(A-D=4.12, B-D=3.61) = 3.61
AB to E: min(A-E=6.08, B-E=5.66) = 5.66

New distance matrix:
      AB     C      D      E
AB [  0,   1.00,  3.61,  5.66  ]
C  [1.00,   0,    2.83,  5.00  ]
D  [3.61,  2.83,   0,    2.00  ]
E  [5.66,  5.00,  2.00,    0   ]
```

### Step 3: Merge Next Closest

Minimum = 1.00 (AB-C)

```
Merge: AB + C → Cluster ABC
New cluster: {A, B, C}
```

Updated clusters: {ABC}, {D}, {E} (3 clusters)

### Step 4: Update Distance Matrix

```
ABC to D: min(AB-D=3.61, C-D=2.83) = 2.83
ABC to E: min(AB-E=5.66, C-E=5.00) = 5.00

New distance matrix:
      ABC    D      E
ABC [  0,   2.83,  5.00  ]
D   [2.83,   0,    2.00  ]
E   [5.00,  2.00,    0   ]
```

### Step 5: Merge Next Closest

Minimum = 2.00 (D-E)

```
Merge: D + E → Cluster DE
```

Updated clusters: {ABC}, {DE} (2 clusters)

### Step 6: Final Merge

```
ABC to DE: min(ABC-D=2.83, ABC-E=5.00) = 2.83

Merge: ABC + DE → All points
```

Final: 1 cluster {A, B, C, D, E}

### Complete Dendrogram

```
  ^
  |                    +---------------+
  |                   /                 \
  |            +-----+                   +-----+
  |           /         \               /       \
  |      +---+           +---+     +---+         +---+
  |     /     \               \   /                 \
  |  +--+     +--+            +--+                   +--+
  | /             \          /                              \
  +--------------+----------+-------------------------------+--->
    A   B   C   D   E

Merge history:
1. A + B at height 1.00
2. (AB) + C at height 1.00
3. D + E at height 2.00
4. (ABC) + (DE) at height 2.83
```

### Linkage Comparison for Same Data

```
Single Linkage:
  ^
  |                    +---------------+
  |                   /                 \
  |            +-----+                   +-----+
  |           /         \               /       \
  |      +---+           +---+     +---+         +---+
  |     /     \               \   /                 \
  |  +--+     +--+            +--+                   +--+
  +--+----+----+----+----+----+----+----+----+----+-------->
  
  Merge heights: 1.0, 1.0, 2.0, 2.83

Complete Linkage:
  ^
  |                    +---------------+
  |                   /                 \
  |            +-----+                   +-----+
  |           /         \               /       \
  |      +---+           +---+     +---+         +---+
  |     /     \               \   /                 \
  |  +--+     +--+            +--+                   +--+
  +--+----+----+----+----+----+----+----+----+----+-------->
  
  Merge heights: 1.0, 2.0, 2.83, 5.00 (different pattern!)

Ward Linkage:
  ^
  |                    +---------------+
  |                   /                 \
  |            +-----+                   +-----+
  |           /         \               /       \
  |      +---+           +---+     +---+         +---+
  |     /     \               \   /                 \
  |  +--+     +--+            +--+                   +--+
  +--+----+----+----+----+----+----+----+----+----+-------->
  
  Merge heights: different values (minimizes variance)
```

---

## Heatmap with Dendrogram Reordering

### Concept

Hierarchical clustering can reorder rows/columns of a heatmap to group similar items together.

### Raw Heatmap (Unordered)

```
Feature Matrix (5 samples × 4 features):

Samples  F1  F2  F3  F4
  A      10   2   8   6
  B      11   3   7   5
  C      12   4   6   4
  D       1  20   2  18
  E       2  19   1  17

Heatmap (no ordering):
     F1 F2 F3 F4
  A  ██ ░░ █░ █░
  B  ██ ░░ █░ █░
  C  ██ ░░ █░ █░
  D  ░░ ██ ░░ ██
  E  ░░ ██ ░░ ██

(█ = high value, ░ = low value)
```

### Dendrogram-Guided Reordering

```
Step 1: Cluster rows (samples)

  Dendrogram for samples:
  
  ^
  |              +-------+
  |             /         \     ← Cut: {A,B,C} and {D,E}
  |        +---+           +---+
  |       /                     \
  |   +--+                        +--+
  |  /                              \
  +--+----+----+----+----+----+------->
     A    B    C    D    E

Step 2: Reorder rows by dendrogram leaf order
  New order: A, B, C, D, E → A, B, C (cluster 1), D, E (cluster 2)

  Reordered Heatmap:
     F1 F2 F3 F4
  A  ██ ░░ █░ █░
  B  ██ ░░ █░ █░
  C  ██ ░░ █░ █░
  --------------  ← cluster boundary
  D  ░░ ██ ░░ ██
  E  ░░ ██ ░░ ██

Step 3: Cluster columns (features)

  Dendrogram for features:
  
  ^
  |            +----------+
  |           /            \      ← Cut: {F1,F3} and {F2,F4}
  |      +---+              +---+
  |     /                      \
  +----+                        +---->
      F1   F3                 F2   F4

Step 4: Reorder columns by dendrogram
  New order: F1, F2, F3, F4 → F1, F3, F2, F4

  Final Heatmap (both rows and columns reordered):
     F1 F3 F2 F4
  A  ██ █░ ░░ █░
  B  ██ █░ ░░ █░
  C  ██ █░ ░░ █░
  ------------------
  D  ░░ ░░ ██ ██
  E  ░░ ░░ ██ ██

Now clear: Samples A-C have high F1/F3, low F2/F4
          Samples D-E have low F1/F3, high F2/F4
```

### Visual Structure

```
Complete clustered heatmap with dendrograms:

        F1   F3   F2   F4
        │    │    │    │
        │    │    │    │    ← Column dendrogram
      A │ ██   █░   ░░   █░ │
      B │ ██   █░   ░░   █░ │
      C │ ██   █░   ░░   █░ │
  ──────┼─────────────────────┼────
      D │ ░░   ░░   ██   ██ │
      E │ ░░   ░░   ██   ██ │
        │                   │
        ↑                   ↑
    Row dendrogram      (heatmap values)
```

---

## Cluster Tree Inversion

### What is Tree Inversion?

Tree inversion occurs when the dendrogram suggests a merge order that contradicts the actual similarity structure.

### Example of Inverted Tree

```
True similarity structure:
  Cluster X: {A, B, C} - very similar to each other
  Cluster Y: {D, E, F} - very similar to each other
  X and Y are quite different from each other

Correct dendrogram (bottom-up merging):
  ^
  |              +-----------+
  |             /             \       ← Merge X and Y (high height, they're different)
  |        +---+               +---+
  |       /                         \
  |   +--+                            +--+
  |  /                                    \
  +--+----+----+----+----+----+----------+---->
     A  B  C  D  E  F

Inverted (incorrect) dendrogram:
  ^
  |      +-------+           +-------+
  |     /         \         /         \    ← Merges A with D first (WRONG - they're dissimilar)
  |  +--+           +--+  +--+           +--+
  | /                  \/                  \
  +                   /\                   +--->
   A  B  C  D  E  F

This inversion happens when:
1. Using inappropriate distance metric
2. Incorrect linkage for data structure
3. Data has non-hierarchical structure
```

### Detecting Inversion via Cophenetic Correlation

```
Scenario: True structure is two well-separated clusters

True distance matrix:
      A    B    C    D    E    F
A  [ 0,   1,   1,  10,  10,  10  ]
B  [ 1,   0,   1,  10,  10,  10  ]
C  [ 1,   1,   0,  10,  10,  10  ]
D  [10,  10,  10,   0,   1,   1  ]
E  [10,  10,  10,   1,   0,   1  ]
F  [10,  10,  10,   1,   1,   0  ]

Correct clustering (single/complete/average/Ward all agree):
  Merge A-B-C first (height ~1)
  Merge D-E-F first (height ~1)
  Merge {A,B,C} with {D,E,F} (height ~10)

Inverted clustering (if algorithm malfunctions):
  Merge A-D (height ~10) ← WRONG: they're from different clusters!
  ...

If inverted: CPCC ≈ 0 or negative (dendrogram doesn't preserve distances)
If correct: CPCC ≈ 1.0 (dendrogram preserves distances well)
```

### Parallelogram Plot for Inversion Detection

```
Cophenetic vs Original distance plot:

  ^
  |  ●
  |     ●
  |        ●      ●
  |               ●
  |                  ●       ●
  |                          ●
  |                              ●       ●
  +--------------------------------------> Original distance

Straight line = perfect CPCC (no inversion)
Scattered = poor CPCC (possible inversion or inappropriate linkage)
```

---

## Summary Diagrams

### Complete Process Summary

```
INPUT: n data points
  │
  ▼
┌─────────────────┐
│ Compute n×n     │
│ distance matrix │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Initialize:     │
│ n clusters      │
│ (each point)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐◄──────┐
│ Find closest    │       │
│ pair of clusters│       │
└────────┬────────┘       │
         │                │
         ▼                │
┌─────────────────┐       │
│ Merge clusters  │       │
│ using linkage   │       │
└────────┬────────┘       │
         │                │
         ▼                │
┌─────────────────┐       │
│ Update distances│       │
│ (linkage rule)  │       │
└────────┬────────┘       │
         │                │
         ▼                │
┌─────────────────┐       │
│ Still >1 cluster?│──Yes─┘
└────────┬────────┘
         │No
         ▼
┌─────────────────┐
│ Output:         │
│ - Dendrogram    │
│ - Cluster labels│
│ - Linkage matrix│
└─────────────────┘
```
