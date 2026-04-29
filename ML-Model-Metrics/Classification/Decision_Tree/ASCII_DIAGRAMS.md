# Decision Tree – Visual Logic (ASCII Diagrams)

## 1. Decision Tree Structure

```
                [X1 <= 5.2?]
                /           \
             Yes             No
            /                 \
    [X2 <= 3.1?]         [Class: 1]
     /          \
   Yes          No
  /              \
[Class: 0]   [Class: 1]

Leaf nodes contain:
  - Class label (majority vote)
  - OR probability distribution: [P(0)=0.8, P(1)=0.2]

Internal nodes contain:
  - Feature name + threshold
  - Number of samples at node
  - Class distribution (e.g., [120, 30] for 120 class-0, 30 class-1)
```

**Interpretation**: Each path from root to leaf is a **classification rule**:
```
IF X1 ≤ 5.2 AND X2 ≤ 3.1 THEN Class = 0
ELSE IF X1 ≤ 5.2 AND X2 > 3.1 THEN Class = 1
ELSE Class = 1
```

---

## 2. Axis-Aligned Splits in Feature Space

```
Feature X2
  ^
  |               Class 1 ●
  |                 ●   ● ●
  |               ●       ●
  |             ●         ●
  |           ●    Split ●----------> X1 = 5.2
  |         ●   line      ●
  |       ●                ●
  |     ●                   ●
  |   ●         Class 0 ●●●●
  | ●
  +------------------------------> Feature X1
```

**Key**: Decision boundaries are **axis-aligned** (parallel to feature axes). Each split is: `feature_j ≤ threshold`.

**Result**: Rectangular decision regions in 2D; hyper-rectangles in higher dimensions.

---

## 3. Gini Impurity Visualization

```
Node with class distribution: [30 Class 0, 70 Class 1]
p0 = 0.3, p1 = 0.7

Gini = 1 - (p0² + p1²) = 1 - (0.09 + 0.49) = 0.42

Pure node [100, 0]: Gini = 1 - (1² + 0²) = 0   ✓
Mixed node [50, 50]: Gini = 1 - (0.25 + 0.25) = 0.5  (max impurity)
```

**Gini vs Entropy** (both measure impurity; Gini = 0.5 at [0.5, 0.5], Entropy = 1.0 at [0.5, 0.5]):

```
Impurity
  1.0 |                   Entropy
      |                  /
      |                 /
      |                /
  0.5 |               /       Gini
      |              /       /
      |             /       /
      |            /       /
  0.0 +-----------/-------/----> p (proportion of class 1)
      0          0.5     1
```

**Split selection**: Choose feature-threshold pair that maximizes **information gain** (reduction in impurity).

---

## 4. Information Gain Example

```
Parent node (n=100):  [60 Class 0, 40 Class 1] → Gini = 0.48

Split on Feature X:
  Left child (n=55):  [50 Class 0, 5 Class 1] → Gini = 0.164
  Right child (n=45): [10 Class 0, 35 Class 1] → Gini = 0.347

Weighted child Gini = (55/100)×0.164 + (45/100)×0.347 = 0.242

Information Gain = 0.48 - 0.242 = 0.238
```

**Tree picks split with highest information gain** (among all features and thresholds tested).

---

## 5. Confusion Matrix for Tree Predictions

```
ACTUAL
        ┌─────────┬─────────┐
        │    0    │    1    │
   ┌────┼─────────┼─────────┼────┐
   │  0 │  TN=85  │  FP=15  │    ← Specificity = 85/100 = 0.85
   ├────┼─────────┼─────────┼────┤
   │  1 │  FN=10  │  TP=90  │    ← Sensitivity = 90/100 = 0.90
   └────┴─────────┴─────────┴────┘
        Precision(1) = 90/(90+15)=0.857
        Recall(1)    = 90/(90+10)=0.900
```

**Tree-specific**: Leaves vote by majority; probabilities = class proportions in leaf.

---

## 6. ROC Curve for Decision Tree

```
TPR
 1.0 |               ● Tree at threshold=0.3
     |             ●
     |           ●
  0.8 |         ●               Random
     |       ●                 (diagonal)
     |     ●
     |   ●
  0.6 | ● Tree at threshold=0.7
     |
     |
     |
  0.4 |
     |
     |
  0.2 |
     |
  0.0 +------------------------------> FPR
      0.0   0.2  0.4  0.6  0.8  1.0

Tree produces discrete probability steps → ROC is stepwise.
Moving threshold down: more positives → ↑TPR, ↑FPR.
```

**Note**: Tree probabilities are **discrete** (e.g., [0, 0.2, 0.5, 0.8, 1.0]), so ROC curve is piecewise constant, not smooth.

---

## 7. Tree Depth vs. Performance (Learning Curve Analog)

```
Metric Score
  0.9 | Train Acc:  ●●●●●●●●●●●●●●●●●●●●●●●●●●●●●
      |             (perfect or near-perfect)
  0.8 | Test Acc:   ●●●
      |               ●●●●●●●●●
      |                     ●●●●●●●●●●●
  0.7 |                           ●●●●●●●●●●●●●●
      |
  0.6 |
      |
      +--------------------------------------> Tree depth
      1     3     5     7     9    11    13

Overfitting region: depth > 7 → train ↑, test ↓ or plateau
Optimal depth: where test score maximizes (around depth 5–7)
Underfitting: depth < 3 (model too simple)
```

**Action**: Use cross-validation to pick `max_depth` at test peak.

---

## 8. Feature Importance Bar Chart (ASCII)

```
Feature Importance Scores
1.0 |███████████████████████████████████████████████  Income      0.35
    |███████████████████████████████████              Credit Age  0.25
0.8 |█████████████████████████                        Debt Ratio  0.20
    |███████████████                                 # Cards     0.15
0.6 |███████                                         Balance     0.10
    |
0.4 |
    |
0.2 |
    |
0.0 +------------------------------------------------>
       Income   Credit_Age  Debt_Ratio  Cards  Balance

Note: Importance sum = 1.0 (normalized)
L1-based (Gini) importance can be biased toward high-cardinality features.
```

---

## 9. Cost-Complexity Pruning Path

```
Alpha (complexity penalty) → ↑

Complexity(trees) = #leaves + α × #samples_in_leaf
                         ↓
                    More leaves → higher complexity
```

**Pruning effect**:
```
Alpha 0.0    : Full deep tree (overfit) → Train acc: 0.98, Test acc: 0.82
Alpha 0.01   : Moderate pruning → Train acc: 0.90, Test acc: 0.85 ✓
Alpha 0.1    : Aggressive pruning → Train acc: 0.80, Test acc: 0.78 (underfit)

Optimal alpha: where test accuracy maximizes.
```

**Visual**: Path of nodes pruned as α increases (weakest link first).

---

## 10. Decision Surface (Non-Linear Boundaries)

```
Feature X2
  ^
  |  ●   ●       ● Class 1
  |    ●   ●   ●
  |  ●       ● ●
  |●             ●
  |  ●         ●
  |    ●     ●
  |      ● ●
  |  Class 0 boundary zig-zags
  |  (axis-aligned rectangles)
  +----------------------------> Feature X1
```

**Observation**: Tree creates **piecewise constant** decision regions (rectangles in 2D).

**Limitation**: Cannot produce diagonal boundaries (unless features combined).

---

## 11. Class Probability Distribution at Leaf

```
Leaf node after split on X1 ≤ 5.2:
  Samples: 100
  Class 0: 40  → P(0) = 0.40
  Class 1: 60  → P(1) = 0.60

Probability histogram:

P(class)
 0.6 |        ██ Class 1
     |       ████
 0.4 |     ██████ Class 0
     |   ████████
 0.2 | ████████████
     |
 0.0 +--------------------> Class
       0        1

Each leaf outputs discrete probability (not smooth like sigmoid).
```

---

## 12. Overfitting Visualization – Training vs. Test Error

```
Error Rate (1 - Accuracy)
  0.0 |                                      
      |            Train error (decreases monotonically)
  0.1 |          ●
      |         ●
      |        ●
  0.2 |       ●
      |      ●
      |     ●
  0.3 |    ●
      |   ●                          Test error (U-shaped)
      |  ●                         ●
  0.4 | ●                       ●
      |                       ●
      |                     ●
  0.5 |                   ●
      |                 ●
      |               ●
  0.6 +--------------------------------> Tree depth
       1   3   5   7   9  11  13

Optimal depth: test error minimum (around depth 5–7)
Prune beyond that to avoid overfitting.
```

---

## 13. Splitting Space – Binary Tree Recursion

```
Root: Split on X1 ≤ 5.2
   ↓
Left child: Split on X2 ≤ 3.1
   ↓
Left-left:  Leaf Class 0
Left-right: Leaf Class 1
   ↓
Right child: Leaf Class 1 (no further splits)
```

**Each internal node** → binary decision → partitions space.

---

## 14. Tree vs. Logistic Regression Decision Boundaries

```
Logistic Regression:          Decision Tree:
Linear boundary               Axis-aligned rectangles

   Class 1                      Class 1
   ●●●●●●●●●●                   ●●●●●●●●●●
   ●     ●                       ●  ●  ●  ●
   ●     ●                       ●  ●  ●  ●
   ●     ●   Straight line       ●  ●  ●  ●
   ●     ●  ==============>      ●  ●  ●  ●  Stepwise
   ●     ●                        rectangles
   ●●●●●●●●●●                   ●●●●●●●●●●

Better for linear separable data   Better for irregular boundaries
Easier to interpret              Harder to interpret (deep trees)
```

---

## Key Takeaways for Decision Trees

1. **Splits are axis-aligned** → rectangular regions.
2. **Probabilities are discrete** (proportions in leaves) → prone to overfitting, need calibration.
3. **Feature importance** from impurity reduction – useful for feature selection.
4. **Pruning critical** – deep trees memorize noise.
5. **Probabilistic output** less reliable than logistic regression; consider Platt scaling if probabilities needed.

---

## Connecting Metrics to Tree Structure

| Diagram | Metric Illustrated |
|---------|--------------------|
| Tree structure | Splitting logic, depth, complexity |
| Gini at nodes | Training impurity, information gain |
| Decision surfaces | Accuracy on different regions |
| Learning curves | Overfitting diagnosis (depth) |
| Feature importance | Which features drive decisions |

---

## Next Steps

- See `METRICS.md` for detailed formulas.
- See `EDGE_CASES.md` for tree-specific pitfalls (overfitting, instability).
- See `INTERVIEW.md` for interview preparation.
