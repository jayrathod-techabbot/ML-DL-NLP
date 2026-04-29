# Decision Tree – Edge Cases & Pitfalls

Decision trees, while intuitive, suffer from unique failure modes. Understanding these is critical for effective use.

---

## 1. **Overfitting – The Memorization Problem**

**Scenario**: Tree grows until every leaf is pure (or nearly so).

**Symptoms**:
- Training accuracy: 99–100%
- Validation/test accuracy: significantly lower (10–30% gap)
- Tree depth excessive (20+ levels for modest dataset)

**Why it happens**: Greedy splitting continues until leaves contain single samples or achieve perfect purity.

**Detection**:
```python
train_acc = tree.score(X_train, y_train)
test_acc = tree.score(X_test, y_test)
if train_acc - test_acc > 0.1:  # >10% gap
    print("Overfitting detected")
```

**Fixes**:
- **Pre-pruning**: Set `max_depth`, `min_samples_split`, `min_samples_leaf`.
- **Post-pruning**: Cost-complexity pruning (`ccp_alpha` in sklearn).
- Use **ensemble methods** (Random Forest, XGBoost) which average out overfitting.

**Rule of thumb**: Minimum samples per leaf ≈ 1% of training data or at least 10–20 samples.

---

## 2. **Instability – Small Data Changes, Very Different Trees**

**Scenario**: Removing or adding a few samples drastically changes tree structure.

**Cause**: Greedy, deterministic splitting; small data change → different feature chosen at root → entirely different tree.

**Visual**:

```
Original data: Split on X1
     Remove 2 outlier points: Split on X2
         Entire tree topology changes
```

**Consequences**:
- Feature importance unstable.
- Predictions variable across retrains.
- Hard to explain/model trust issues.

**Mitigations**:
- Use ** ensembles** (Random Forest averages many trees).
- **Prune aggressively** (simpler trees more stable).
- **Boostrap aggregation** (bagging).

---

## 3. **Axis-Aligned Bias – Cannot Capture Diagonal Boundaries**

**Scenario**: True decision boundary is linear but diagonal (e.g., x1 + x2 = 5).

**Tree behavior**: Creates **staircase approximation** with many splits.

```
Actual boundary: 45° line
Tree boundary: Zig-zag with many rectangular steps
```

**Result**: Needs many splits → deep tree → overfitting.

**Detection**: Training accuracy high but requires depth >> log₂(N).

**Fix**:
- Feature engineering: Create `X3 = X1 + X2` and split on X3.
- Use non-axis-aligned models (SVM with RBF, logistic regression with interaction terms).

---

## 4. **Feature Selection Bias Towards High-Cardinality Features**

**Scenario**: Categorical feature with many unique values (e.g., user_id, zip_code).

**Problem**: Information gain biased toward features that create many splits (more pure leaves easily).

**Example**: `user_id` with 1000 users, 100 samples → can split to get pure leaves → high information gain, but perfectly overfits.

**Detection**:
- Feature importance shows user_id or ID-like feature at top.
- Tree splits on unique values (each value gets own branch).

**Fix**:
- Remove high-cardinality categoricals or group them.
- Use **target encoding** instead of one-hot (reduces cardinality).
- Use `max_features` parameter in Random Forest.

---

## 5. **Extrapolation Impossibility – Cannot Predict Outside Training Range**

**Scenario**: Test data has feature values beyond training min/max.

**Tree behavior**: Sends sample to leaf based on training splits. If `x_test` is beyond training range, it goes to extreme leaf, but prediction is just leaf's training average (unsmoothed).

**Result**: Poor generalization to out-of-distribution data.

**Example**: Training house prices: $100K–$500K. Test house: $1M → sent to rightmost leaf → predicts average of expensive houses (still way below $1M).

**Compared to linear regression**: LR extrapolates linearly; tree **does not extrapolate** (piecewise constant).

**Mitigation**:
- Ensure training covers expected range.
- Use models that extrapolate (linear models, Gaussian processes).
- Cap/floor predictions to observed range.

---

## 6. **The "Nearest Neighbor" Effect – High Variance**

**Scenario**: Tree depends heavily on single samples or small clusters.

**Cause**: Deep splits isolate small groups → leaf predictions driven by few points.

**Example**: A single fraud case in a leaf → that leaf predicts fraud → model flags all samples reaching that leaf.

**Result**: Unstable, unreliable predictions.

**Detect**: Inspect tree or check leaf sample counts (`tree.apply(X)` returns leaf IDs; `np.bincount` samples per leaf).

**Fix**: Increase `min_samples_leaf` (e.g., to 20–50).

---

## 7. **Missing Value Handling Surprises**

**Scenario**: Missing values in features; sklearn's default behavior: send samples with missing value **down both branches**, weighting by proportion of samples in each branch.

**Effect**: A sample can partially go left and partially right → prediction = weighted average of both leaf predictions.

**Problem**: Can produce **fractional class probabilities** not seen in training.

**Example**: Leaf A predicts [0.9, 0.1], Leaf B predicts [0.2, 0.8], sample goes 70% A, 30% B → final [0.69, 0.31].

**When it matters**: Interpretability, production serialization (custom code must replicate).

**Fix**:
- Impute missing values before training (median, mean).
- Use algorithms with native missing value handling (XGBoost, LightGBM).

---

## 8. **Data Type Mismatches**

**Scenario**: Mixing categorical and numeric without proper encoding.

**Pitfalls**:
- Passing categorical strings to sklearn → error or unintended ordinal encoding.
- One-hot creating sparse matrix → some tree implementations don't handle sparse well (though sklearn does).

**Fix**:
```python
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])
```

---

## 9. **Class Imbalance – Tree Biased Toward Majority**

**Scenario**: 95% Class 0, 5% Class 1.

**Tree behavior**: Early splits find majority-majority leaves (high purity on majority), minority samples pushed to mixed leaves.

**Result**: Minority class recall extremely low.

**Detection**: Confusion matrix shows many FN for minority.

**Fix**:
- `class_weight='balanced'` (adjusts impurity measure to weight classes).
- Resample (oversample minority, undersample majority).
- Use **balanced accuracy** or **F1-score** to evaluate.

---

## 10. **Leakage Through "future" Features**

**Scenario**: Feature engineered using information not available at prediction time.

**Example**: `avg_transactions_last_30d` computed from all data including test period → information leakage.

**Tree impact**: Splits on this predictive feature → artificially high metrics.

**Detection**:
- Unrealistically high accuracy (>0.95 on hard problem).
- Feature importance dominated by "temporal" or "post-event" features.

**Fix**:
- Strict temporal split or forward-chaining CV.
- Feature engineering only from historical window available at prediction.

---

## 11. **Shallow Trees – High Bias**

**Scenario**: `max_depth=2` on complex non-linear problem.

**Symptoms**:
- Train accuracy low (e.g., 65%)
- Test accuracy similarly low
- Underfitting (model capacity insufficient)

**Fix**:
- Increase `max_depth`, `min_samples_leaf` less restrictive.
- Add more features (non-linear transformations).
- Switch to ensemble (Random Forest) or non-linear model.

---

## 12. **Sensitive to Outliers (in target or features)**

**Scenario**: Target outlier (mislabeled sample) or feature outlier.

**Tree behavior**: Splits can isolate outlier into its own leaf → pure but meaningless.

**Consequence**: Overfitting to noise; unstable splits.

**Detection**:
- Single-sample leaves at depth << tree max depth.
- Outlier samples predicted correctly but neighbors mispredicted.

**Fix**:
- Increase `min_samples_leaf` to require more samples per leaf.
- Robust scaling or outlier removal.
- Use Random Forest (averaging reduces impact).

---

## 13. **Monotonicity Violations**

**Scenario**: Business expects monotonic relationship (e.g., higher income → lower default risk).

**Tree behavior**: Can create non-monotonic patterns (income high → risk low, income very high → risk high due to few samples).

**Result**: Model violates domain constraints.

**Fix**:
- Enforce monotonic constraints (available in XGBoost, LightGBM, CatBoost).
- Use **isotonic regression** post-tree.
- Engineer features to capture monotonic trends.

---

## 14. **Missing Feature Interactions**

**Scenario**: True decision depends on `X1 * X2` interaction.

**Tree behavior**: May create deep tree with alternating splits on X1 then X2 to approximate interaction, but inefficient.

**Result**: Poor performance or overfitting.

**Detection**: Partial dependence plots show interaction; tree doesn't capture efficiently.

**Fix**:
- Add interaction features explicitly before tree.
- Use Random Forest (many trees can capture interactions better).

---

## 15. **Bias-Variance Trade-off Visualization**

```
Model Complexity
   |
   |  Variance   ┌──────────── Bias ↓
   |    ↑        │
   |    │        │
   |    │        │
   |    │        │
   |    │        │
   |    │        │
   +----------------------> Error
        Underfit    Overfit
        (high bias) (high variance)

Decision tree with no depth limit → high variance (overfit)
Decision tree with depth=2   → high bias (underfit)
Optimal depth in middle.
```

---

## Real Case Studies

### Case 1: Credit Scoring – 1000 features, 10K samples
- **Issue**: Deep tree (depth 25), train AUC 0.99, test AUC 0.68.
- **Root cause**: Overfitting + feature selection bias.
- **Fix**: `max_depth=8`, `min_samples_leaf=50`, Random Forest with 100 trees → test AUC 0.76.

### Case 2: Medical diagnosis – rare disease (1%)
- **Issue**: Decision tree predicts all negative → 99% accuracy.
- **Root cause**: Imbalance + greedy split favors majority.
- **Fix**: `class_weight='balanced'`, F1-score optimization → recall ↑ from 0% to 65%, precision 40%.

### Case 3: Retail pricing – pricing rules interpretable by business
- **Issue**: Deep tree (depth 15) hard to explain to stakeholders.
- **Fix**: `max_depth=4` → simpler rules, slight accuracy drop from 0.82 to 0.79 but increased adoption.

---

## Diagnostic Checklist for Decision Trees

Before deploying a tree model:

- [ ] **Depth reasonable** (< log₂(N) typically, or use CV)
- [ ] **Minimum samples per leaf** ≥ 10–50 (depends on N)
- [ ] **Feature importance** plausible (no ID features, no leakage)
- [ ] **Validation metrics** similar to training (gap < 5–10%)
- [ ] **Confusion matrix** inspected for class imbalance issues
- [ ] **Tree visualization** (for shallow trees) checked for logical splits
- [ ] **Calibration** checked (reliability diagram) – often needs Platt scaling
- [ ] **Stability tested** – retrain with bootstrapped samples, check prediction variance
- [ ] **Monotonicity constraints** applied if domain requires
- [ ] **No data leakage** – features only from pre-prediction time

---

## Comparison with Other Classifiers

| Issue | Decision Tree | Random Forest | Logistic Regression |
|-------|--------------|---------------|---------------------|
| Overfitting | High (needs pruning) | Low (averaging) | Low (linear) |
| Stability | Low | High | High |
| Interpretability | High (small tree) | Low (ensemble) | High (coefficients) |
| Non-linear | Yes | Yes | No (without engineering) |
| Extrapolation | No | No | Yes (linear) |
| Handles missing | Built-in | Built-in | Requires imputation |

---

**Bottom line**: Single decision trees are **unstable and prone to overfitting**. Use for:
- Quick baseline.
- Interpretable rules (depth ≤ 4).
- Base estimator for ensembles.

For production, prefer **Random Forest** or **Gradient Boosted Trees** unless strict interpretability requirement favors shallow tree.
