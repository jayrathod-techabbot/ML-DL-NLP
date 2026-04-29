# Logistic Regression – Visual Logic (ASCII Diagrams)

## 1. Decision Boundary in 2D Feature Space

```
Feature X2
  ^
  |                       Class 1
  |                       ●   ●   ●
  |                 ●          ●
  |             ●              ●
  |          ●                 ●
  |       ●        Decision     ●
  |    ●          Boundary       ●
  | ●----------------------------● --> Decision boundary (w·x + b = 0)
  | ●         Class 0            ●
  | ●     ●           ●          ●
  | ●   ●   ●       ●   ●       ●
  | ● ●       ●   ●       ●     ●
  |●-----------●-●-----------●---●--> Feature X1
  |
  +----------------------------------->
```

**Explanation**: Logistic regression learns a linear decision boundary. Points on one side → Class 1; other side → Class 0. The boundary position is determined by the learned weights `w` and bias `b`.

---

## 2. Sigmoid Function – Probability Mapping

```
Probability
  1.0 |                                        
      |                                 ●
  0.9 |                               ●
      |                             ●
  0.8 |                           ●
      |                         ●
  0.7 |                       ●
      |                     ●
  0.6 |                   ●
      |                 ●
  0.5 |---------------●------------------> Decision threshold (0.5)
      |             ●
  0.4 |           ●
      |         ●
  0.3 |       ●
      |     ●
  0.2 |   ●
      | ●
  0.0 +----------------------------------->
         -∞        0        +∞
            Logit (z = w·x + b)
```

**Key points**:
- Sigmoid maps any real number to [0, 1]
- `z = 0` → probability = 0.5 (decision boundary)
- `z → +∞` → probability → 1 (certain Class 1)
- `z → -∞` → probability → 0 (certain Class 0)

---

## 3. Confusion Matrix Layout

```
                    ACTUAL
                ┌─────────┬─────────┐
                │  YES   │   NO   │
        ┌───────┼─────────┼─────────┤
        │  YES  │   TP   │   FP   │ ← Precision = TP/(TP+FP)
PRED   ├───────┼─────────┼─────────┤
ICTED  │   NO  │   FN   │   TN   │ ← Specificity = TN/(TN+FP)
        └───────┴─────────┴─────────┘
              ↑                   ↑
              Recall = TP/(TP+FN)  (1 - Specificity)
```

**Metrics derived**:
- Accuracy = (TP + TN) / Total
- F1 = 2 × Precision × Recall / (Precision + Recall)

---

## 4. ROC Curve – Detailed Explanation with Examples

### What is ROC?

**ROC** = Receiver Operating Characteristic curve.
- Plots **True Positive Rate (TPR)** vs. **False Positive Rate (FPR)** across all classification thresholds.
- Shows trade-off: to catch more positives (↑TPR), you accept more false alarms (↑FPR).

```
True Positive Rate (Recall) = TP / (TP + FN)
  "What % of actual positives did we catch?"

False Positive Rate = FP / (FP + TN) = 1 - Specificity
  "What % of actual negatives were falsely flagged?"
```

---

### Full ROC Diagram with Threshold Annotations

```
TPR (Recall)
 1.0 |                                          Perfect (0,1)
     |                                          ●
     |                                        ●
     |                                      ●
     |                                    ●
 0.8 |                                  ●
     |                                ●
     |                              ●
     |                            ●
 0.6 |                          ●
     |                        ●
     |                      ●
     |                    ●
 0.4 |                  ●           Your Model (AUC=0.85)
     |                ●
     |              ●
     |            ●
 0.2 |          ●
     |        ●
     |      ●
     |    ●
 0.0 |●  Random (AUC=0.5)
     +--------------------------------------> FPR
      0.0   0.2   0.4   0.6   0.8   1.0
```

**Points along curve** correspond to different thresholds:
- **Threshold = 1.0** (rightmost): Predict positive only if p=1 → FP=0, TP=0 → (FPR=0, TPR=0)
- **Threshold = 0.0** (leftmost): Predict positive always → FP=TN, TP=TP → (FPR=1, TPR=1)
- **Threshold = 0.5**: Somewhere in middle (trade-off point)

---

### Worked Example: Computing ROC Points

**Scenario**: 10 samples with true labels and predicted probabilities.

| Sample | True Label | Predicted P(1) |
|--------|-----------|----------------|
| A      | 1         | 0.92           |
| B      | 1         | 0.85           |
| C      | 1         | 0.76           |
| D      | 1         | 0.65           |
| E      | 0         | 0.58           |
| F      | 1         | 0.44           |
| G      | 0         | 0.38           |
| H      | 0         | 0.22           |
| I      | 0         | 0.15           |
| J      | 0         | 0.08           |

**Counts**: Positives = 5 (A,B,C,D,F), Negatives = 5 (E,G,H,I,J)

**Step 1**: Sort by predicted probability descending.

**Step 2**: For each possible threshold (between consecutive scores), compute TPR & FPR.

| Threshold | Predict Positive if p ≥ | TP | FP | TN | FN | TPR = TP/5 | FPR = FP/5 |
|-----------|----------------------|----|----|----|----|-----------|-----------|
| 1.00      | p ≥ 1.00             | 0  | 0  | 5  | 5  | 0.00      | 0.00      |
| 0.92      | p ≥ 0.92             | 1  | 0  | 5  | 4  | 0.20      | 0.00      |
| 0.85      | p ≥ 0.85             | 2  | 0  | 5  | 3  | 0.40      | 0.00      |
| 0.76      | p ≥ 0.76             | 3  | 0  | 5  | 2  | 0.60      | 0.00      |
| 0.65      | p ≥ 0.65             | 4  | 0  | 5  | 1  | 0.80      | 0.00      |
| 0.58      | p ≥ 0.58             | 4  | 1  | 4  | 1  | 0.80      | 0.20      |
| 0.44      | p ≥ 0.44             | 5  | 1  | 4  | 0  | 1.00      | 0.20      |
| 0.38      | p ≥ 0.38             | 5  | 2  | 3  | 0  | 1.00      | 0.40      |
| 0.22      | p ≥ 0.22             | 5  | 3  | 2  | 0  | 1.00      | 0.60      |
| 0.15      | p ≥ 0.15             | 5  | 4  | 1  | 0  | 1.00      | 0.80      |
| 0.08      | p ≥ 0.08             | 5  | 5  | 0  | 0  | 1.00      | 1.00      |
| 0.00      | p ≥ 0.00             | 5  | 5  | 0  | 0  | 1.00      | 1.00      |

**Step 3**: Plot points (FPR, TPR):
```
(0.00, 0.00) → (0.00, 0.20) → (0.00, 0.40) → (0.00, 0.60) → (0.00, 0.80)
→ (0.20, 0.80) → (0.20, 1.00) → (0.40, 1.00) → (0.60, 1.00) → (0.80, 1.00) → (1.00, 1.00)
```

**Step 4**: Connect with line segments (axis-aligned steps).

---

### Calculating AUC Numerically

**AUC** = area under ROC curve. Two methods:

#### Method 1: Trapezoidal Rule (from ROC points)

Using step-function approximation (sklearn style):
```
AUC = Σ (FPR[i+1] - FPR[i]) × TPR[i]
```

From our example:
```
Segments:
1. (0.00→0.00): ΔFPR=0, TPR=0 → area=0
2. (0.00→0.00): ΔFPR=0, TPR=0.2 → area=0
3. (0.00→0.00): ΔFPR=0, TPR=0.4 → area=0
4. (0.00→0.00): ΔFPR=0, TPR=0.6 → area=0
5. (0.00→0.20): ΔFPR=0.20, TPR=0.8 → area=0.20×0.8=0.16
6. (0.20→0.20): ΔFPR=0, TPR=1.0 → area=0
7. (0.20→0.40): ΔFPR=0.20, TPR=1.0 → area=0.20×1.0=0.20
8. (0.40→0.60): ΔFPR=0.20, TPR=1.0 → area=0.20
9. (0.60→0.80): ΔFPR=0.20, TPR=1.0 → area=0.20
10. (0.80→1.00): ΔFPR=0.20, TPR=1.0 → area=0.20

Total AUC = 0 + 0 + 0 + 0 + 0.16 + 0 + 0.20 + 0.20 + 0.20 + 0.20 = **0.96**
```

#### Method 2: Mann-Whitney U / Wilcoxon (probabilistic interpretation)

**AUC = P(model scores positive > model scores negative)**
- Take all positive-negative pairs (5×5=25 pairs).
- Count how many times positive's score exceeds negative's score.
- Add 0.5 for ties.

From our example:
```
Positives: [0.92, 0.85, 0.76, 0.65, 0.44]
Negatives: [0.58, 0.38, 0.22, 0.15, 0.08]

Compare each positive vs each negative:
0.92 > all 5 negatives → 5 wins
0.85 > all 5 negatives → 5 wins
0.76 > all 5 negatives → 5 wins
0.65 > all 5 negatives → 5 wins
0.44 > 0.38, 0.22, 0.15, 0.08 (4 wins), tie with 0.58? 0.44 < 0.58 → no tie
Total wins = 5+5+5+5+4 = 24
Total pairs = 5×5 = 25
AUC = 24/25 = 0.96 ✓
```

---

### Interpretation of AUC Values

```
AUC Range    Quality    Interpretation
-----------  --------   ------------------------------------
0.90 – 1.0   Excellent  Exceptional discrimination
0.80 – 0.90  Good       Strong discrimination
0.70 – 0.80  Fair       Acceptable discrimination
0.60 – 0.70  Poor       Weak discrimination
0.50 – 0.60  Bad        Slightly better than random
0.45 – 0.50  Useless    No practical value
0.40 – 0.45  Inverse    Invert predictions
< 0.40       Worse      Seriously flawed
```

### Sample Business Interpretations

**Case 1**: AUC = 0.92 (Medical diagnosis)
- "Given a random sick patient and a random healthy patient, the model will correctly rank the sick one as higher risk 92% of the time."

**Case 2**: AUC = 0.68 (Customer churn)
- "Moderate discrimination. Model somewhat useful but will make many errors. Need to combine with business rules."

**Case 3**: AUC = 0.52 (Fraud detection)
- "Essentially random. Don't deploy; collect more features or relabel data."

---

### Threshold Selection via ROC – Numerical Example

Using same data, we want to choose threshold optimizing **F1-score**.

| Threshold | TP | FP | FN | Precision = TP/(TP+FP) | Recall = TP/(TP+FN) | F1 = 2PR/(P+R) |
|-----------|----|----|----|----------------------|-------------------|---------------|
| 0.92      | 1  | 0  | 4  | 1.000                | 0.20              | 0.33          |
| 0.85      | 2  | 0  | 3  | 1.000                | 0.40              | 0.57          |
| 0.76      | 3  | 0  | 2  | 1.000                | 0.60              | 0.75          |
| 0.65      | 4  | 0  | 1  | 1.000                | 0.80              | 0.89          |
| 0.58      | 4  | 1  | 1  | 0.800                | 0.80              | 0.80          ✓ Max F1
| 0.44      | 5  | 1  | 0  | 0.833                | 1.00              | 0.91          (FN=0, but FP>0)
| 0.38      | 5  | 2  | 0  | 0.714                | 1.00              | 0.83          |
| 0.22      | 5  | 3  | 0  | 0.625                | 1.00              | 0.77          |

**Best F1**: At threshold 0.58 (TPR=0.8, FPR=0.2) with F1=0.80.
- We catch 80% of positives with 1 false positive.
- This is our **optimal operating point** on ROC.

Plot this point on ROC: (FPR=0.2, TPR=0.8) marked with ◊.

---

### ROC Curve for Multiple Models – Comparative Analysis

```
TPR
 1.0 |            Model A (AUC=0.95)
     |           ●
     |          ●
     |         ●
     |        ●
 0.8 |       ●            Model B (AUC=0.82)
     |      ●            ●
     |     ●            ●
     |    ●            ●
 0.6 |   ●            ●   Model C (AUC=0.68)
     |  ●            ●   ●
     | ●            ●   ●
     |●            ●   ●
 0.4 |            ●   ●
     |            ●   ●
     |            ●   ●
     |            ●   ●
 0.2 |            ●   ●
     |            ●   ●
     |            ●   ●
 0.0 +-----------●---●---> FPR
      0.0       0.3  0.6

Choosing:
- If you need high TPR and can accept FPR → Model A at (0.3, 0.9)
- If you need low FPR (<0.1) → no model good; consider collecting more features
- If balanced metrics → Model A dominates B, C everywhere → choose A
```

**Dominance**: Model A's curve lies entirely above B and C → A strictly better at all thresholds → **A dominates**.

**Crossing curves**: One model better at low FPR, other at high FPR → threshold-dependent choice.

---

### AUC as a Probability – Deeper Intuition

**AUC = P(score_pos > score_neg)**

**Proof via counting**:
- List all positive-negative pairs.
- For each pair, check if model ranks positive higher (score larger).
- Proportion of correctly ranked pairs = AUC.

**Example**: 3 positives [0.9, 0.7, 0.3], 3 negatives [0.8, 0.5, 0.2]:
```
Pairs (P,N):
(0.9,0.8): ✓  (0.9>0.8)
(0.9,0.5): ✓
(0.9,0.2): ✓
(0.7,0.8): ✗  (0.7<0.8)
(0.7,0.5): ✓
(0.7,0.2): ✓
(0.3,0.8): ✗
(0.3,0.5): ✗
(0.3,0.2): ✓

Wins: 6, Ties: 0, Total: 9 → AUC = 6/9 = 0.67
```

**Business meaning**: If you randomly pick one fraud transaction and one legitimate transaction, your model has a 67% chance of giving the fraud a higher risk score.

---

### Why AUC Doesn't Tell Whole Story

**Scenario**: Model X: AUC=0.92, but at threshold=0.5:
- Precision = 0.10 (only 10% of alerts are true fraud)
- Max possible F1 at any threshold = 0.25 (still poor)

**Problem**: AUC averaged over all thresholds; business uses one threshold. High AUC ≠ high precision at chosen threshold.

**Solution**: Examine **precision-recall curve** alongside ROC, or compute **expected F1 at operating threshold**.

---

### Visualizing Multiple Thresholds on ROC

```
TPR
 1.0 |● T=0.1
     | ●
     |  ● T=0.3
     |   ●
     |    ● T=0.5
 0.8 |     ●
     |      ● T=0.7
     |       ●
     |        ● T=0.9
 0.6 |         ●
     |
     |
 0.4 |
     |
     |
 0.2 |
     |
 0.0 +----------> FPR
      0.0   0.2

As threshold ↓:
  → More positives predicted
  → TP ↑ (good) but FP ↑ (bad)
  → Move up-right along ROC
```

**Mark your chosen threshold** (e.g., business requires recall ≥ 90% → find threshold achieving TPR=0.9, read corresponding FPR). That FPR is your false alarm rate.

---

### Confidence Intervals for AUC

**DeLong's method**: Nonparametric variance estimation for AUC.

```
AUC = 0.85
95% CI = [0.81, 0.89]
```

**Interpretation**: True AUC (population) likely between 0.81–0.89. Wide CI indicates uncertainty (small test set). Use bootstrapping if DeLong unavailable.

---

### When ROC-AUC is Misleading

1. **Extreme class imbalance**: ROC may look great (AUC=0.95) but precision terrible because TN huge; PR-AUC better.
2. **Cost asymmetry**: AUC treats FPR and FNR equally; business may weight differently → analyze cost curve instead.
3. **Calibration not assessed**: A model can have AUC=0.95 but probabilities poorly calibrated (e.g., all positives scored 0.51, negatives 0.49).
4. **Changing prevalence**: AUC invariant to class ratio – doesn't reflect real-world deployment prevalence.

---

### Summary of ROC-AUC Advantages & Limitations

**Advantages**:
✓ Threshold-independent (single number summary)
✓ Invariant to class imbalance (unlike accuracy)
✓ Captures ranking quality
✓ Interpretable as probability

**Limitations**:
✗ Ignores calibration
✗ Can be high despite poor precision at operational threshold
✗ Assumes equal cost for FP and FN (FPR vs TPR symmetric)
✗ Not ideal for highly imbalanced data → use PR-AUC

---

---

## 5. Precision-Recall Curve

```
Precision
  1.0 |●
      | ●
      |  ●
      |   ●
  0.8 |    ●
      |     ●
      |      ●
      |       ●
  0.6 |        ●
      |         ●
      |          ●
      |           ●
  0.4 |            ●
      |             ●
      |              ●
      |               ●
  0.2 |                ●
      |                 ●
      |                  ●
      |                   ●
  0.0 +--------------------------------------------------> Recall
      0.0                     0.5                      1.0
      
Note: PR curve focuses on positive class performance.
When classes are imbalanced, PR-AUC > ROC-AUC in discriminative power.
```

**Interpolation**: Precision is monotonically decreasing; we take max precision for recall ≥ r.

---

## 6. Calibration Curve (Reliability Diagram)

```
Probability
  1.0 |           ●
      |         ●   ●
      |       ●       ●
  0.8 |     ●           ●
      |   ●               ●
      | ●                   ●
      |●                     ●
  0.6 |                       ●
      |                         ●
      |                           ●
      |                             ●
  0.4 |                               ●
      |                                 ●
      |                                   ●
      |                                     ●
  0.2 |                                       ●
      |                                         ●
      |                                           ●
      |                                             ●
  0.0 +------------------------------------------------> 
        0.0   0.2    0.4    0.6    0.8    1.0
              Mean predicted probability
              
Perfectly calibrated: Points on diagonal
Over-confident: Points below diagonal
Under-confident: Points above diagonal
```

**Logistic regression**: Generally well-calibrated (points near diagonal).

---

## 7. Cost Matrix Visualization

```
                 ACTUAL
              ┌─────────┬─────────┐
              │   Pos   │   Neg   │
        ┌─────┼─────────┼─────────┼─────┐
        │  P  │   TP    │   FP    │  ↑
PRED   ├─────┼─────────┼─────────┼─────┤  Cost(FP)=C_FP
        │  N  │   FN    │   TN    │  ↓
        └─────┴─────────┴─────────┴─────┘
              Cost(FN)=C_FN
              
Total expected cost:
  Cost = C_TP×P(TP) + C_FP×P(FP) + C_FN×P(FN) + C_TN×P(TN)

Business decision: Choose threshold minimizing expected cost,
not necessarily maximizing accuracy or F1.
```

---

## 8. Threshold Selection Impact

```
Probability threshold: 0.5 vs. 0.3 vs. 0.7

At threshold = 0.5:
  Predict Positive if p ≥ 0.5
  Balanced Precision & Recall (often optimal F1)

At threshold = 0.3 (more liberal):
  Predict Positive if p ≥ 0.3
  ↑ Recall (catch more positives)
  ↓ Precision (more false alarms)

At threshold = 0.7 (more conservative):
  Predict Positive if p ≥ 0.7
  ↑ Precision (very confident positives)
  ↓ Recall (miss some actual positives)

Visual:

  Instance sorted by score:
  [0.92] [0.87] [0.76] [0.65] [0.58] [0.44] [0.38] [0.22] [0.15]
           ↑                       ↑                ↑
        threshold=0.7           threshold=0.5    threshold=0.3
        TP: 2                   TP: 4            TP: 7
        FP: 0                   FP: 1            FP: 3
```

---

## 9. Learning Curves – Overfitting Detection

```
Performance Metric
  │                              ● Train (perfect fit)
  │                            ●
  │                          ●
  │                        ●
  │                      ●
  │                    ●
  │                  ●
  │                ●
  │              ●
  │            ●
  │          ●
  │        ●           ● Test (generalization gap)
  │      ●           ●
  │    ●           ●
  │  ●           ●
  │●           ●
  +------------------------------------> Training examples
  Small set              Large set
  
Overfitting: Large gap between train and test curves.
Underfitting: Both curves converge at low performance.
Healthy: Curves converge at high performance with small gap.
```

**Logistic regression regularization** (L1/L2) reduces overfitting gap.

---

## 10. Feature Importance via Coefficients

```
Feature weights (w_i):
  
  Feature A  |==========| +2.5  (strong positive)
  Feature B  |=====|   +1.2  (moderate positive)
  Feature C  |===|     +0.8  (weak positive)
  Feature D  |---|      0.0  (no effect)
  Feature E  |-|      -0.5  (weak negative)
  Feature F  |==|     -1.1  (moderate negative)
  Feature G  |========| -2.3  (strong negative)
  
Positive weight → increases log-odds of Class 1
Negative weight → decreases log-odds of Class 1

Magnitude indicates feature importance (with feature scaling).
```

---

## 11. Multi-Class Confusion Matrix Heatmap (ASCII)

```
True\Pred |  C0  |  C1  |  C2  |  C3
----------+------+------+------+------
    C0    |██████|      |██    | 
          | 150  |   0  |  30  |   0
    C1    |      |██████|      |██
          |   0  | 180  |   0  |  20
    C2    |██    |      |██████|    
          |  25  |   0  | 200  |   0
    C3    |      |██    |      |██████
          |   0  |  15  |   0  | 160

█ = Correct predictions (diagonal)
  = Misclassifications (off-diagonal)

Interpretation:
- Diagonal dominance: Good performance
- Off-diagonal bright spots: Confusion between those class pairs
- Row-wise: Actual distribution
- Column-wise: Predicted distribution
```

---

## 12. Probability Distribution Separation

```
Predicted Probability Density

  1.0 |               Class 1
      |              ████
      |            ████████
  0.8 |          ████████████
      |        ████████████████
      |      ████████████████████
  0.6 |    ████████████████████████
      |  ████████████████████████████
      |████████████████████████████████
  0.4 |                                 Class 0
      |                                 ████
      |                                ████████
  0.2 |                              ████████████
      |                            ████████████████
      |                          ████████████████████
  0.0 +------------------------------------------------>
        0.0    0.2     0.4     0.6     0.8     1.0
                    Predicted probability

Better separation → more distinct peaks → higher AUC
Overlapping distributions → lower AUC, harder to threshold
```

---

## 13. Decision Boundary in Higher Dimensions (Conceptual)

```
3D visualization (x1, x2, x3):

     x3
      |
      |       Class 1 (above plane)
      |      ●●●
      |    ●●   ●●
      |  ●         ●●
      | ●             ●
      |●               ●
      +-----------------●----> x1
     /|                  ●
    / |                   ●
   /  |                    ●
  /   |Class 0 (below plane) ●
 x2   |
      |
      
Decision boundary: Plane defined by w₁x₁ + w₂x₂ + w₃x₃ + b = 0

In n-dimensional space: Hyperplane (n-1 dimensional)
```

---

## 14. Cost Curve – Decision-Theoretic Alternative to ROC

When error costs are asymmetric, ROC not optimal. Use cost curves.

```
Cost = C_FN × FN + C_FP × FP
     = C_FN × N × (1 - TPR) + C_FP × N × FPR
Normalized cost per instance:
   cost_norm = C_FN × (1 - TPR) + C_FP × FPR

Given: C_FN = 10 (missed fraud costs $10K), C_FP = 1 (false alarm costs $1K)
Threshold → (TPR, FPR) → compute cost

Example operating points:
  Threshold 0.9: TPR=0.4, FPR=0.1 → cost = 10×0.6 + 1×0.1 = 6.1
  Threshold 0.5: TPR=0.8, FPR=0.4 → cost = 10×0.2 + 1×0.4 = 2.4 ✓ Best
  Threshold 0.1: TPR=1.0, FPR=0.9 → cost = 10×0.0 + 1×0.9 = 0.9 ✓ Even better

Choose threshold minimizing cost, NOT max F1.
```

**Visual cost line**: For given cost ratio β = C_FP / C_FN, draw line with slope -β on ROC; tangent point = optimal threshold.

---

## 15. Precision-Recall Curve vs. ROC – When Each Matters

```
Scenario A: Balanced data (50% positive)

  ROC: AUC=0.85            PR: AUC=0.83
  Both curves informative.

Scenario B: Imbalanced data (1% positive)

  ROC: AUC=0.90 (looks great!)
     Why? TN huge → FPR low even with many FPs → curve stays high.
  
  PR:  AUC=0.30 (reveals problem)
     Precision very low because few TP among many FP.
     PR curve shows actual performance on rare positive class.
```

**Rule**: If positive class ≤ 10%, **PR-AUC more reliable** for model selection.

---

## Key Takeaways for ROC/AUC

1. **AUC = probability** that positive ranks higher than negative.
2. **ROC curve** shows all possible TPR/FPR trade-offs.
3. **Threshold choice** depends on business costs, not AUC.
4. **High AUC ≠ good precision** at your chosen threshold → check PR curve.
5. **Use with imbalanced data**: PR-AUC often more actionable.
6. **Stability**: AUC variance high with small test sets → report confidence intervals.
7. **Compare models**: Dominant curves (always above) always better; crossing curves → threshold-dependent choice.

---

## Connecting Visuals to Metrics

| Diagram | Primary Insight | Metric Highlighted |
|---------|----------------|-------------------|
| Decision boundary | Model separability | Accuracy, Error rate |
| Sigmoid curve | Probability calibration | Log Loss, Brier Score |
| Confusion matrix | Class-wise performance | Precision, Recall, F1 |
| ROC curve | TPR/FPR trade-off | AUC, threshold selection |
| PR curve | Precision-Recall trade-off | Average Precision, F1 at threshold |
| Calibration curve | Probability reliability | Log Loss, Brier Score |
| Learning curves | Overfitting detection | Generalization gap |
| Probability densities | Model separability | AUC, Log Loss |
| Cost curve | Cost-sensitive threshold | Expected cost minimization |
| Threshold impact | Precision/Recall shift | F1 optimization |
