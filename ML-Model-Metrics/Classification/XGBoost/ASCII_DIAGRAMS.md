# XGBoost ASCII Diagrams & Visual Explanations

## 1. Boosting Iterative Process (Residual Fitting)

```
┌─────────────────────────────────────────────────────────────────┐
│                    BOOSTING ITERATION CYCLE                     │
└─────────────────────────────────────────────────────────────────┘

Round 0 (Initial):                Round 1 (Add Tree 1):           Round 2 (Add Tree 2):
┌─────────────┐                  ┌─────────────┐                 ┌─────────────┐
│  ŷ⁰ = 0.0   │───┐              │  ŷ¹ = f₁   │                 │  ŷ² = f₁+f₂│
│             │   │ gradient     │ (corrects  │───┐ gradient   │ (corrects   │
│  Residual = │◄──┘  = y-ŷ⁰    │  residual) │   │ = y-ŷ¹    │  residual)  │
│  (y - 0)    │                  │            │◄──┘            │             │
└─────────────┘                  └─────────────┘               └─────────────┘
       │                                │                               │
       ▼                                ▼                               ▼
    Train      ─────────────────────────▶ Train                          Train
   Tree 1 on   │   Residual y - ŷ⁰       Tree 2 on   Residual y - ŷ¹      Tree 3 on   ...
   full data   │                         residual   │                     residual
               │                         data       ▼                     data
               │                                 Train                     Train
               │                                Tree 2                     Tree 3
               ▼
            f₁(x)

Legend:
  Solid arrow: forward pass (prediction)
  Dashed arrow: backward pass (gradient computation)
  ━━━: sequential boosting rounds
```

---

## 2. Tree Addition Sequence (Additive Model)

```
┌──────────────────────────────────────────────────────────────────────┐
│                     ADDITIVE MODEL STRUCTURE                          │
├──────────────────────────────────────────────────────────────────────┤
│                                                                       │
│   ŷ = Σ fₖ(x)  where k ∈ {1, 2, ..., K}                             │
│                                                                       │
│   ┌─────────────┐  +  ┌─────────────┐  +  ┌─────────────┐            │
│   │  Tree 1     │     │  Tree 2     │     │  Tree 3     │  ...       │
│   │  f₁(x)      │     │  f₂(x)      │     │  f₃(x)      │            │
│   └─────────────┘     └─────────────┘     └─────────────┘            │
│       │                     │                     │                  │
│       ▼                     ▼                     ▼                  │
│   Region       +   Residual Region     +   Refinement Region        │
│   Primary      +   Correction Layer    +   Fine-tuning              │
│   Pattern                                                                 │
│                                                                         │
│   Final ŷ = base_score + η·f₁ + η·f₂ + η·f₃ + ... + η·f_K             │
│                                                                         │
└───────────────────────────────────────────────────────────────────────┘
```

---

## 3. Gradient Visualization in Function Space

```
              FUNCTION SPACE ASCENT (Newton's Method)
         (Loss Landscape + Gradient Descent Trajectory)

        Loss L(ŷ)                                                                   
        ▲                                                                           
        │                                     • Trajectory                         
        │                                ╱╱                                      
        │                             ╱╱╱                                        
        │                          ╱╱╱╱                                          
        │                       ╱╱╱╱╱                                          
        │                    ╱╱╱╱╱╱                                          
        │                 ╱╱╱╱╕                                              
        │              ╱╱╱╱╱╱                                               
        │           ╱╱╱╱╱╱╱                                                 
        │        ╱╱╕╱╱╱╱                                                   
        │     ╱╱╱╱╱╱╱                                                        
        │  ╱╱╱╱╱╱╱                                                            
        │╱╱╱╱╱╱                                                               
        └───────────────────────────────────► Function (ŷ)                      
                          Step η                                                
                          (Learning Rate)                                        

Iteration k:
- Compute gradient g = ∂L/∂ŷ (1st derivative, residual direction)
- Compute hessian h = ∂²L/∂ŷ² (2nd derivative, curvature)
- Fit tree to -g/h (approx Newton step)
- Update ŷ ← ŷ - η · (g/h)  [negative gradient descent]

Each tree moves parameters down the steepest descent direction in functional space.
```

---

## 4. Feature Importance Bar Chart (Gain vs. Cover vs. Weight)

```
PROPORTIONAL FIXED-WIDTH BAR CHART

Feature: f1 (age)          Feature: f2 (income)        Feature: f3 (credit_score)
───────────────           ─────────────────          ──────────────────────
Gain:   ████████ 40%      Gain:  ██████ 25%           Gain:  ███████ 35%
Cover:  ██████ 30%        Cover: ████████ 45%         Cover: ████ 20%
Weight: ████ 20%          Weight: ███████ 40%         Weight: ████ 20%

Legend:
  Gain = total reduction in loss (primary metric)
  Cover = number of samples affected (coverage)
  Weight = times feature used (raw count)

Interpretation:
  f1 (age): High predictive power (gain 40%), moderate coverage (30%)
  f2 (income): Moderate gain (25%), highest coverage (45%) → appears in many splits
  f3 (credit_score): Good gain (35%), low coverage (20%) → precise splits on few points
```

---

## 5. Learning Curves for Different Learning Rates (eta)

```
                TRAINING vs VALIDATION AUC OVER BOOSTING ROUNDS
                (Multiple eta values on same plot)

AUC ▲
    │                                     eta=0.3 (fast)
0.9 ├──────────╲    ╲    ╲    ╲    ╲    ╲    ╲    ╲    ╲    ╲
    │            ╲    ╲    ╲    ╲    ╲    ╲    ╲    ╲    ╲    ╲
0.8 ├             ╲    ╲    ╲    ╲    ╲    ╲    ╲    ╲    ╲    ╲
    │              ╲    ╲    ╲    ╲    ╲    ╲    ╲    ╲    ╲    ╲   eta=0.1
0.7 ├               ╲    ╲    ╲    ╲    ╲    ╲    ╲    ╲    ╲    ◄  (converges slower
    │                ╲    ╲    ╲    ╲    ╲    ╲    ╲    ╲    ╲      but less overfit)
0.6 ├                 ╲    ╲    ╲    ╲    ╲    ╲    ╲    ╲    ◄───── eta=0.03
    │                  ╲    ╲    ╲    ╲    ╲    ╲    ╲    ◄─────────  (most robust,
0.5 ├                   ╲    ╲    ╲    ╲    ╲    ╲    ◄─────────────   needs more rounds)
    │                    ╲    ╲    ╲    ╲    ╲    ◄───────────────────
0.4 ├                     ╲    ╲    ╲    ╲    ◄─────────────────────────
    │                      ╲    ╲    ╲    ◄───────────────────────────── Validation
0.3 ├                       ╲    ╲    ◄──────────────────────────────────
    │                        ╲    ◄───────────────────────────────────────
0.2 ├                         ◄──────────────────────────────────────────── Training
    │                                                                       (eta=0.3)
    └────────────────────────────────────────────────────────────────────────►
     0   100  200  300  400  500  600  700  800  900  1000
                          n_estimators (rounds)

Visual cues:
  • Solid = Validation AUC (for each eta)
  • Dashed = Training AUC (overfitting gap)
  • eta=0.03: Slowest convergence but smallest gap
  • eta=0.3: Fastest but largest overfitting gap
  • eta=0.1: Balanced middle ground
```

---

## 6. ROC-AUC Improvement Over Iterations (Per Boosting Round)

```
                ROC CURVE EVOLUTION THROUGH BOOSTING ROUNDS
                (Shift from random to separability)

True Positive Rate (TPR)
  1.0 │                                              Round K=500
      │                                            ╱╲
      │                                          ╱╱  ╲
  0.8 │                                        ╱╱    ╲
      │                                      ╱╱      ╲
      │                                    ╱╱        ╲
  0.6 │            Round K=100           ╱╱          ╲
      │           ╱╲                  ╱╱              ╲
      │         ╱╱  ╲               ╱╱                ╲
  0.4 │       ╱╱    ╲            ╱╱                   ╲
      │     ╱╱      ╲         ╱╱                       ╲
      │   ╱╱        ╲      ╱╱                          ╲
  0.2 │ ╱╱          ╲   ╱╱                             ╲
      │╱╱            ╲╱╱                                ╲
  0.0 └─────────────────────────────────────────────────►
          0    0.2   0.4   0.6   0.8    1.0
                   False Positive Rate (FPR)

Round progression:
  Round 0: ŷ = 0.5 (random) → AUC = 0.50, TPR=FPR diagonal
  Round 5: Weak classifier → AUC ≈ 0.60, slight separation
  Round 50: Good separation → AUC ≈ 0.80
  Round 500: Optimal fit → AUC ≈ 0.92 (overfitting begins later)

AUC per round:
  K=0   → 0.50 (baseline)
  K=10  → 0.65
  K=50  → 0.80
  K=100 → 0.86
  K=300 → 0.91  ← Best iteration (early stopping)
  K=500 → 0.90  ← Starts overfitting
```

---

## 7. Handling Imbalanced Data with scale_pos_weight

```
              CLASS WEIGHT EFFECT ON DECISION BOUNDARY
              (Positive class gains importance)

Example: 95% Negative (Class 0), 5% Positive (Class 1)

WITHOUT scale_pos_weight (neutral):
────────────────────────────────────────────────────
  w_neg = 1.0 × gradient_neg
  w_pos = 1.0 × gradient_pos
  → Dense negative region dominates split decisions
  → Boundary placed near negative majority
  → Poor recall on positive class (TPR ≈ 0.30)

WITH scale_pos_weight = 19 (95/5):
────────────────────────────────────────────────────
  w_neg = 1.0 × gradient_neg
  w_pos = 19.0 × gradient_pos
  → Error on 1 positive ≈ 19× cost of error on 1 negative
  → Tree splits prioritize capturing positives
  → Boundary shifts toward negative majority
  → Better recall (TPR ≈ 0.75) at cost of more false positives

Visual:

  Feature Space                          scale_pos_weight=1          scale_pos_weight=19
─────────────────────────────────────────────────────────────────────────────────────────────────
      │
  +   │  + +   +   +                +   + +   +   +                    + + + + + + + + +     +
  (positive)  │                                     (95 neg)                    │              │
      │                                │                                       │             │
      ├────────────────────────►         ├─────────────────────                   ├─────────────────
      │                                 │                                         │
      │                                 │                                         │
      │                                 │                                         │
  -   │  - - - - - - - - - - -        - - - - - - - - - - - - -             - - - - - - -
  (negative)│                            │                                       │
      │                                 │                                         │

Decision Boundary:                    [far left]                              [closer to center]
Positive Recall:                      30%                                     75%
False Positive Rate:                  10%                                     45%

Effect on metrics:
  BEFORE:  Accuracy = 95% (trivial), AUC = 0.62, F1 = 0.25
  AFTER:   Accuracy = 88% (balanced), AUC = 0.87, F1 = 0.55
```

---

## 8. Missing Value Handling Diagram

```
                    XGBOOST SPLIT ON MISSING VALUES

Example: Feature "income" with missing values in 15% of rows

Standard split node:
  ├── income <= 50k  ──► [left child]
  └── income > 50k   ──► [right child]

With missing values, XGBoost learns optimal SIDE for MISSING during training:

Training phase:
  ┌───────────────────────────────────────────────────────┐
  │ For each candidate split:                             │
  │   1. Compute gain if MISSING → left                     │
  │   2. Compute gain if MISSING → right                    │
  │   3. Choose direction with higher gain                  │
  └───────────────────────────────────────────────────────┘

Resulting learned direction for "income" split:
  ┌───────────────────────────────────────────────────────┐
  │  income <= 50k?                                       │
  │      │                                                │
  │      ├── YES ──► Left child                           │
  │      │                                                │
  │      └── NO ──► Right child                           │
  │            ├── value present & > 50k                   │
  │            └── MISSING ──► (auto-chosen side)          │
  │                   Based on training: missing → RIGHT   │
  └───────────────────────────────────────────────────────┘

Optimal direction varies by feature:
  Feature "age":    missing → LEFT  (missing people tend younger)
  Feature "income": missing → RIGHT (missing people tend higher income)
  Feature "married": missing → LEFT (missing often unmarried)

Result: No imputation needed, direction learned automatically.
```

---

## 9. Parallelization Architecture (Block-wise Processing)

```
                              XGBOOST PARALLEL ARCHITECTURE
                              (Feature Parallelism + histogram)

Level 1: Data Block Splitting (multi-threaded)
─────────────────────────────────────────────────────────────────
Thread 1    Thread 2     Thread 3     Thread 4     Thread 5
  │            │            │            │            │
  ▼            ▼            ▼            ▼            ▼
┌─────┐    ┌─────┐    ┌─────┐    ┌─────┐    ┌─────┐
│Row  │    │Row  │    │Row  │    │Row  │    │Row  │
│1-20k│    │20k- │    │40k- │    │60k- │    │80k- │
│     │    │40k  │    │60k  │    │80k  │    │100k │
└─────┘    └─────┘    └─────┘    └─────┘    └─────┘
   │          │           │           │           │
   └──────────┴───────────┴───────────┴───────────┘
                   │
          Block-wise histogram aggregation
                   ▼
         ┌─────────────────────┐
         │  Global histogram   │ ← Reduced communication
         │  (64 bins/feature)  │    vs exact greedy
         └─────────────────────┘
                   │
Level 2: Feature Parallelism (colsample_bytree)
─────────────────────────────────────────────────────────────────
         ┌──────────────────────────────┐
         │ Tree constructor thread      │
         │  (uses subset of features)   │
         └──────────┬───────────────────┘
                    │
        ┌───────────┼───────────┐
        ▼           ▼           ▼
    Feature   Feature    Feature
    block 1  block 2   block 3  ← Parallel histogram
    (cols     (cols      (cols     computation
     0-10)    11-20)    21-30)

Result: O(T · D · B) complexity instead of O(T · n · D · B)
  T = trees, D = features, B = bins, n = rows (reduced to blocks)
```

---

## 10. Monotonic Constraints Visualization

```
  MONOTONIC CONSTRAINTS ON SPLITS
  (Forcing feature relationship direction)

Feature: price (must increase as price increases)
─────────────────────────────────────────────────────────────
  Without constraint:                 With monotonic constraint:
───────────                      ───────────────
 price   │                         price   │
         ▼                              ▼
    ┌─────────┐                  ┌─────────┐
    │ Split:  │                  │ Split:  │
    │ price   │                  │ price   │
    │ > 10k   │                  │ > 10k   │
    └────┬────┘                  └────┬────┘
         │  left = 3.0                │  left = 2.5  ← Always
         ▼                            ▼         increase
    ┌─────────┐                  ┌─────────┐
    │  pred   │                  │  pred   │
    │  = 3.0  │                  │  = 2.5  │    with price
    └─────────┘                  └─────────┘    (non-decreasing)
         │                              │
         ▼                              ▼
    ┌─────────┐                  ┌─────────┐
    │ Split:  │                  │ Split:  │
    │ price   │                  │ price   │
    │ > 50k   │                  │ > 50k   │
    └────┬────┘                  └────┬────┘
         │  left = 4.2                │  left = 3.8  ← Increases
         ▼                            ▼
    ┌─────────┐                  ┌─────────┐
    │  pred   │                  │  pred   │
    │  = 4.2  │                  │  = 3.8  │
    └─────────┘                  └─────────┘
         │                              │
         ▼                              ▼
    Right pred                       Right pred
    = 2.8 (lower!)                   = 3.2 (higher!) ← Valid direction

Setting: model.set_monotone_constraints({'price': 1})  # 1 = increasing
```

---

## 11. Tree Structure with Leaves and Weights

```
           SAMPLE TREE (depth=2, 4 leaves)

                    [X₁ ≤ 5.2]?
                    /         \
                   /           \
           [X₂ ≤ 3.1]?      [X₁ > 5.2]
            /       \            |
           /         \           |
     [X₃ ≤ 1.8]?  [X₂ > 3.1] [X₄ ≤ 7.5]?
       /     \        |         /     \
      /       \       |        /       \
  Leaf: w=-0.4  Leaf:  Leaf: w=0.7  Leaf:  Leaf: w=0.3
  (node 3)     w=0.1 (node4) (node5)   w=-0.2
                                (node6)

Weight assignment:
  Each leaf stores a real-valued weight w_j.
  Prediction for sample x: navigate tree; end at leaf j; output w_j.
  Final boosted prediction: η·w_j added to running sum.

Leaf values computed via:
  w_j* = - G_j / (H_j + λ)    (from Newton step)
  where G_j = Σᵢ∈Iⱼ gᵢ (sum of gradients)
        H_j = Σᵢ∈Iⱼ hᵢ (sum of hessians)
```

---

## 12. Gradient & Hessian Per Class (Binary)

```
                    RESIDUAL CALCULATION PER CLASS

Binary logistic objective: L = y·log(p) + (1-y)·log(1-p)
  where p = σ(ŷ) = 1/(1+e⁻^ŷ)

Derivatives:
  gᵢ = ∂L/∂ŷᵢ = pᵢ - yᵢ                        (gradient, residual)
  hᵢ = ∂²L/∂ŷᵢ² = pᵢ (1 - pᵢ)                 (hessian, curvature)

Instance-level table:
┌─────────┬─────┬─────────┬───────────┬────────────┐
│ Sample  │ y   │ ŷ (raw)  │ p = σ(ŷ)  │ g = p-y    │
├─────────┼─────┼─────────┼───────────┼────────────┤
│   1     │ 1   │  2.1    │ 0.891     │ -0.109     │
│   2     │ 0   │ -0.5    │ 0.378     │ +0.378     │
│   3     │ 1   │  0.8    │ 0.690     │ -0.310     │
│   4     │ 0   │ -1.2    │ 0.231     │ +0.231     │
└─────────┴─────┴─────────┴───────────┴────────────┘

Positive class (y=1) needs higher ŷ → g negative (pull up)
Negative class (y=0) needs lower ŷ → g positive (push down)

Tree building:
  For each leaf candidate, compute:
    G = Σ (gᵢ) over samples in leaf
    H = Σ (hᵢ) over samples in leaf
    Gain = ½[G_left²/(H_left+λ) + G_right²/(H_right+λ) − (G_parent²/(H_parent+λ))] − γ

Choose split maximizing Gain.
```

---

## 13. Subsampling & Column Sampling Effects

```
                     STOCHASTIC GRADIENT BOOSTING

Without subsampling:                With subsample=0.8, colsample=0.6:

 Each tree:                        Each round:
 ┌───────────────────┐            • Random 80% of rows
 │   Full dataset    │            • Random 60% of columns
 │   (100% rows)     │            • Tree built on subset
 │   (100% cols)     │            • Next round: new random draw
 └───────────────────┘            → Ensembling effect
                                                                       ┌──────────┐
 Advantages:                                                          │ Tree 1   │ ← rows
 - Deterministic                                                      │ cols A,B │   {1,3,5,7…}
 - Consistent feature order                                           │ targets │   {A,B,D}
                                                                       └──────────┘
 Disadvantages:                                                         │
 - High variance between rounds                                         │
 - Overfitting risk                                                    └──────────┘
                                                                       │ Tree 2   │ ← rows
                                                                       │ cols B,C │   {2,4,6,8…}
                                                                       │ targets │   {B,C,E}
                                                                       └──────────┘
 Result: Ensemble diversity; reduced correlation between trees
 Effective bagging + boosting hybrid.
```

---

## File Index: METRICS.md | ASCII_DIAGRAMS.md | EDGE_CASES.md | INTERVIEW.md