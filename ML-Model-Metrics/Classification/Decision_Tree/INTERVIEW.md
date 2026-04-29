# Decision Tree – Interview Mastery

Interview questions from Junior to Staff Engineer level, with model answers.

---

## Junior Level

### Q1: What is a decision tree and how does it work?

**Answer**:
A decision tree is a flow-chart-like structure for classification/regression:
- **Internal nodes**: Tests on features (e.g., "age ≤ 30?").
- **Branches**: Outcomes of test (Yes/No).
- **Leaf nodes**: Class label (classification) or value (regression).

**How it works**:
1. Start at root node with all data.
2. Find best feature-threshold split that best separates classes (using Gini impurity or entropy).
3. Recursively split child nodes.
4. Stop when: max depth reached, node pure, or too few samples.
5. To predict: traverse tree from root to leaf; return leaf's majority class.

**Why popular**: Easy to understand, visualizable, handles non-linear relationships, no feature scaling needed.

---

### Q2: What is Gini impurity? How is it different from entropy?

**Answer**:

**Gini impurity** at node t:
```
Gini(t) = 1 - Σ_k p_k²
```
where `p_k` = proportion of class k in node.

**Entropy**:
```
H(t) = - Σ_k p_k log₂(p_k)
```

**Both measure node impurity** (0 = pure, max = 0.5 for Gini at [0.5,0.5], 1.0 for Entropy at [0.5,0.5]).

**Differences**:
- **Gini**: Faster to compute (no log), tends to isolate largest class.
- **Entropy**: Can create slightly more balanced trees; more sensitive to changes in probabilities.
- In practice, **little difference** in tree quality; Gini default in sklearn.

---

### Q3: How does a decision tree make predictions?

**Answer**:

Given a new sample:
1. Start at root node.
2. At each internal node, check feature value against threshold.
   - If `feature ≤ threshold` → go left; else → go right.
3. Continue until reach a leaf node.
4. **Classification**: Return **majority class** in that leaf.
   Alternatively, return **class probabilities** = class proportions in leaf.
5. **Regression**: Return **mean target value** of training samples in leaf.

**Example**: Leaf has samples: [Class 0: 30, Class 1: 70] → predict Class 1 (or probabilities [0.3, 0.7]).

---

### Q4: What is pruning and why is it necessary?

**Answer**:

**Pruning** = removing branches/leaves to simplify tree.

**Why necessary**:
- Unpruned trees **overfit**: memorize training data, poor generalization.
- Deep trees have high variance (sensitive to data fluctuations).

**Types**:

1. **Pre-pruning** (early stopping):
   - Stop split if: `max_depth` reached, `min_samples_split` too few, `min_impurity_decrease` too small.
   - Prevents tree from growing too deep.
   - Simpler, faster.

2. **Post-pruning** (cost-complexity pruning):
   - Grow full tree, then remove branches that don't improve validation performance.
   - More optimal; sklearn's `DecisionTreeClassifier(ccp_alpha=...)`.
   - Balances tree complexity vs. accuracy.

**Analogy**: Pre-pruning = stop writing when you hit word limit. Post-pruning = write freely then edit down.

---

### Q5: What are the stopping criteria for splitting a node?

**Answer**:

Common stopping criteria:

1. **Purity**: All samples in node belong to same class (Gini=0, entropy=0).
2. **Maximum depth**: `max_depth` parameter reached.
3. **Minimum samples to split**: Node has fewer than `min_samples_split` samples (default=2).
4. **Minimum samples per leaf**: Split would create leaf with < `min_samples_leaf` samples.
5. **Minimum impurity decrease**: Split's information gain < `min_impurity_decrease`.
6. **Maximum number of leaf nodes**: `max_leaf_nodes` reached.
7. **No split improves impurity**: Best split has zero gain.

**Default sklearn**: Split until pure or `min_samples_split=2`.

---

### Q6: How do you handle missing values in a decision tree?

**Answer**:

**Surrogate splits** (CART algorithm):
- For each split on feature X, find **surrogate feature** that best mimics the split.
- When X is missing, use surrogate to direct sample.

**Scikit-learn approach** (simpler):
- **Send sample down both branches**, weighted by proportion of training samples that went each way.
- **Prediction** = weighted average of both leaf predictions.

**Example**: Node splits on `income` → missing income?
  - 60% of training samples went left → 0.6 weight to left leaf prediction
  - 40% went right → 0.4 weight to right leaf

**Best practice**: Impute missing values before training (median, mean, or model-based) for control.

---

### Q7: What is feature importance in a decision tree?

**Answer**:

**Gini importance** (default in sklearn):
```
Importance(f) = Σ_{nodes splitting on f} (N_node / N_total) × Δ_impurity
```
where `Δ_impurity` = (parent impurity - weighted avg children impurity).

**Interpretation**: Total reduction in impurity (Gini or entropy) contributed by feature f across all splits.

**Range**: [0, 1] after normalization (sum = 1).

**Example**: If feature "income" used in 3 splits with gains 0.1, 0.05, 0.02 on nodes with 100, 50, 30 samples → total importance = (100/1000)×0.1 + (50/1000)×0.05 + (30/1000)×0.02.

**Alternative**: **Permutation importance** – more reliable, model-agnostic: shuffle feature, measure drop in metric (e.g., accuracy).

---

### Q8: Why are decision trees non-parametric?

**Answer**:

**Non-parametric** = no fixed number of parameters determined before training; model structure grows with data.

**Contrast with parametric** (e.g., linear regression):
- Parametric: Fixed number of coefficients (`w`) regardless of data size.
- Non-parametric (tree): Number of nodes/leaves depends on data complexity, depth grows with N.

**Implication**: Trees can model arbitrarily complex relationships given enough depth and data.

---

### Q9: How would you prevent a decision tree from overfitting?

**Answer**:

**Strategies**:

1. **Pre-pruning (hyperparameters)**:
   - `max_depth`: Limit tree depth (e.g., 5–10).
   - `min_samples_split`: Require minimum samples to consider split (e.g., 20).
   - `min_samples_leaf`: Minimum samples per leaf (e.g., 10).
   - `max_features`: Consider subset of features at each split (reduces correlation between splits).

2. **Post-pruning**:
   - Cost-complexity pruning (`ccp_alpha` in sklearn). Tune α on validation set.

3. **Ensemble methods**:
   - Random Forest or Gradient Boosting (bagging/boosting reduces variance).

4. **Validation**:
   - Use validation set or cross-validation to choose pruning parameters.
   - Monitor train vs. validation accuracy gap.

5. **Simplify**:
   - Remove irrelevant features (feature selection first).
   - Increase `min_impurity_decrease`.

**Rule of thumb**: Start with `max_depth=5` and increase if underfitting; use `min_samples_leaf=20` for stability.

---

### Q10: What is the difference between CART and ID3/C4.5?

**Answer**:

All are decision tree algorithms:

| Algorithm | Split criterion | Target type | Branches | Missing values |
|-----------|----------------|-------------|----------|----------------|
| **CART** (sklearn) | Gini impurity | Classification & Regression | Binary | Yes (surrogate) |
| **ID3** | Information gain (entropy) | Classification only | Multi-way (one per category) | No |
| **C4.5** | Gain ratio (entropy correction) | Classification | Multi-way | Yes |

**CART (Classification and Regression Trees)**:
- Binary splits (feature ≤ threshold).
- Handles both classification and regression.
- Uses Gini impurity (faster).
- Default in sklearn.

**ID3**: Only categorical features; creates multi-way splits (one branch per category). No pruning.

**C4.5**: Extends ID3: handles continuous features (by finding threshold), handles missing values, uses gain ratio to avoid bias toward multi-valued features, includes pruning.

---

## Mid Level

### Q11: Derive Gini impurity for a binary node.

**Answer**:

**Node with**:
- `n` samples total
- `n₀` samples of class 0 → `p₀ = n₀/n`
- `n₁` samples of class 1 → `p₁ = n₁/n`

**Definition**:
```
Gini = 1 - Σ_k p_k² = 1 - (p₀² + p₁²)
```

**Derivation** (probability of misclassification if randomly assign label by class distribution):
- Pick random sample, classify by randomly selecting class according to `p_k`.
- P(misclassify) = 1 - P(correctly assign its true class).
- But Gini also interpreted as **variance** of class indicator random variable.

**Example**: Node [30 class 0, 70 class 1]:
```
p₀=0.3, p₁=0.7
Gini = 1 - (0.09 + 0.49) = 0.42
```
Pure node [100, 0]: Gini = 1 - (1²+0²) = 0. Max impurity at [50, 50]: Gini = 0.5.

---

### Q12: How does a decision tree handle categorical features?

**Answer**:

**CART approach** (sklearn):
- **Ordered categories**: Sort categories by mean target value (for binary classification, sort by proportion of class 1). Then treat as ordered, find optimal split point.
  Example: Feature "size" = {S, M, L}. Sort by target mean: S (0.2), M (0.5), L (0.8). Possible splits: S|M,L or S,M|L.
- **Multi-way split**: Not used in CART (uses binary splits only). Each categorical value gets its own branch if few categories; else grouped.

**ID3/C4.5**: Multi-way splits directly (one branch per category).

**Best practice**:
- Preprocess: One-hot encode (but explodes dimensionality) or target encoding (use mean target per category, with CV to avoid leakage).
- In tree: if cardinality high (e.g., zip code), tree may overfit; consider grouping or dropping.

---

### Q13: Explain the difference between Gini importance and permutation importance.

**Answer**:

**Gini importance** (a.k.a. mean decrease impurity):
- Computed during training.
- Sum of impurity decreases across all splits using feature, normalized.
- **Pros**: Fast, no extra computation.
- **Cons**: Biased toward high-cardinality features; correlated features get diluted importance.

**Permutation importance**:
- Post-hoc: shuffle one feature's values, recompute validation metric, measure drop.
- `permutation_importance(tree, X_val, y_val)`.
- **Pros**: Unbiased, model-agnostic, reflects actual predictive power.
- **Cons**: Slower (needs re-scoring), requires held-out set.

**Example**: Feature "user_id" has high Gini importance (many splits) but permutation importance zero (randomizing doesn't change accuracy) → Gini lied.

**When to use**: Always prefer permutation importance for reporting, Gini for quick feature selection during prototyping.

---

### Q14: What is the bias-variance trade-off in decision trees?

**Answer**:

**Bias**: Error from oversimplified model (underfitting).
- Shallow tree → high bias → cannot capture patterns.

**Variance**: Error from sensitivity to training data fluctuations.
- Deep tree → high variance → overfits noise.

**Trade-off**:
```
Shallow tree (max_depth=2):    Bias high, Variance low → underfit
Deep tree (max_depth=None):    Bias low, Variance high → overfit
Optimal depth: Bias low, Variance moderate → best generalization
```

**Visualizing**: Validation error vs. depth is U-shaped. Minimum gives optimal bias-variance balance.

**Managing trade-off**:
- Control `max_depth`, `min_samples_leaf` to increase bias (simplify) → reduce variance.
- Use ensembles (Random Forest) to reduce variance without increasing bias much.

---

### Q15: Why are decision trees considered non-linear models?

**Answer**:

**Linear model**: Output = `w·x + b` (linear combination). Decision boundary is straight line (or hyperplane).

**Decision tree**: Sequence of **if-else** rules on individual features:
```
IF x1 ≤ t1 THEN IF x2 ≤ t2 THEN ... → class A
ELSE ...
```

The composition of multiple axis-aligned splits creates a **piecewise-constant** approximation that is non-linear in the original feature space.

**Example**: A tree with splits on `x1` then `x2` creates rectangular regions, not a single line → non-linear decision boundary.

**Further**: Trees can approximate any decision boundary given enough depth (universal approximator for axis-aligned boundaries).

---

### Q16: What is cost-complexity pruning?

**Answer**:

**Cost-complexity pruning** (also called weakest link pruning):
- Define complexity: `Cost(tree) = Error(tree) + α × |leaves|`
  - `α` = complexity parameter (penalty per leaf).
  - More leaves → higher complexity cost.
- For each `α`, find minimal-cost subtree of original tree.
- As `α` increases, more branches pruned (simpler tree).

**Procedure** (sklearn's `ccp_alpha`):
1. Compute **pruning sequence**: all subtrees obtained by successively pruning weakest branches.
2. For each subtree, compute error on validation set (or via CV).
3. Choose `α` that gives best validation score (or subtree with minimal CV error).

**Why "weakest link"**: At each step, prune the branch whose removal results in smallest increase in error (most "insignificant" branch).

---

### Q17: How would you interpret a decision tree with depth 4 to a business stakeholder?

**Answer**:

**Approach**:
1. **Export tree as rules**:
   ```python
   from sklearn.tree import export_text
   tree_rules = export_text(tree, feature_names=feature_names)
   ```
2. **Visualize** (`plot_tree`) for small tree.
3. **Explain top 3–5 splits** (most important decisions):
   - "The most important factor is credit utilization > 30%. If yes, 80% default risk."
   - "Among high-utilization users, income < $50K further increases risk to 90%."
4. **Use feature importance bar chart**: "Top drivers: utilization (40%), income (25%), age (15%)..."
5. **Compare to business intuition**: "This aligns with our hypothesis that high debt-to-income ratio predicts churn."

**Key**: Keep it simple; focus on top-level splits; avoid leaf-level noise.

---

### Q18: What are the main hyperparameters you would tune for a decision tree?

**Answer**:

**Structure-controlling**:
- `max_depth`: Maximum tree depth (prevent overfitting).
- `min_samples_split`: Minimum samples to consider split (default=2).
- `min_samples_leaf`: Minimum samples per leaf (smooth predictions).
- `max_leaf_nodes`: Limit total leaves.

**Split quality**:
- `criterion`: `'gini'` (default) or `'entropy'` (rarely matters).

**Feature selection at splits**:
- `max_features`: Number of features to consider at each split (default=None = all). Lower → more randomness, reduces correlation between splits (used in Random Forest).

**Stopping**:
- `min_impurity_decrease`: Minimum impurity decrease to split.

**Tuning strategy**:
Use `GridSearchCV` or `RandomizedSearchCV`:
```python
params = {
    'max_depth': [3, 5, 7, 10, None],
    'min_samples_leaf': [1, 5, 10, 20],
    'min_samples_split': [2, 10, 20]
}
```
Cross-validate on F1-score or relevant business metric.

---

### Q19: How does `max_features` affect a single decision tree vs. Random Forest?

**Answer**:

**Single Decision Tree** (`max_features` parameter):
- If `max_features=None`: Consider **all features** at each split → greedy, best split found among all.
- If `max_features=m < p`: Randomly select `m` features at each split → more randomness.
  - **Effect on single tree**: Increases bias (might miss best split), reduces variance (less sensitive to individual feature quirks).
  - **Why?**: If one feature is extremely predictive, tree will always split on it early → similar trees across bootstraps (low diversity). Limiting features encourages different splits.

**Random Forest**:
- Default `max_features='sqrt'` (classification) or `'log2'`.
- Each tree in forest considers random subset at each split → trees decorrelated.
- **Result**: Ensemble variance reduced (averaging decorrelated trees).
- **Bias-variance**: Slight ↑ bias, large ↓ variance → better overall performance.

---

### Q20: Explain how decision tree loss differs from linear regression loss.

**Answer**:

**Decision tree (classification)**: Optimizes **impurity reduction** (Gini or entropy) at each split. No explicit global loss function minimized by gradient descent. Splitting is greedy (local optimum).

**Linear regression**: Minimizes **mean squared error** globally:
```
Loss(w) = Σ (y_i - w·x_i)²
```
Convex → gradient descent finds global optimum.

**Key differences**:
- **Optimization**: Tree – greedy, non-convex, discrete splits; Linear regression – convex, continuous.
- **Decision boundary**: Tree – axis-aligned rectangles; Linear – linear hyperplane.
- **Overfitting control**: Tree – pruning/stopping; Linear – L2/L1 regularization.
- **Loss surface**: Tree – combinatorial (NP-hard to find optimal tree); Linear – smooth.

---

## Senior Level

### Q21: Prove that the Gini impurity split criterion is equivalent to maximizing information gain for binary classification.

**Answer**:

**Definitions**:

Parent node impurity: `I_parent`
Child nodes (left/right) impurities: `I_left`, `I_right`
Samples: `N_parent`, `N_left`, `N_right`

**Information gain using Gini**:
```
Gain = I_parent - (N_left/N_parent) × I_left - (N_right/N_parent) × I_right
```

**Claim**: Maximizing this is identical to minimizing weighted child Gini.

**Proof**:

For a candidate split `s`:
```
Gini_parent = 1 - (p₀² + p₁²)
Gini_left = 1 - (p₀|L² + p₁|L²)
Gini_right = 1 - (p₀|R² + p₁|R²)

Weighted child Gini:
  WCG(s) = (N_L/N) Gini_left + (N_R/N) Gini_right

Gain(s) = Gini_parent - WCG(s)
```

Maximizing Gain(s) ⇔ minimizing WCG(s) because `Gini_parent` constant across splits.

Therefore, **Gini-based split criterion = minimizing weighted child impurity**.

**Equivalence to error reduction**: Gini impurity proportional to classification error for binary case:
- Error rate = 1 - max(p₀, p₁)
- Gini = 2p(1-p) (for binary where p = p₁)
- Both minimized when node pure.

---

### Q22: How would you implement a decision tree from scratch (without sklearn)?

**Answer**:

**Core algorithm (CART for classification)**:

```python
import numpy as np

class Node:
    def __init__(self, feature_idx=None, threshold=None, left=None, right=None, value=None):
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  # leaf: class distribution or majority class

def gini(y):
    """Gini impurity of label vector y."""
    if len(y) == 0:
        return 0
    p = np.bincount(y) / len(y)
    return 1 - np.sum(p**2)

def best_split(X, y):
    """Find best feature-threshold split."""
    n_samples, n_features = X.shape
    best_gain = -1
    best_feat, best_thresh = None, None
    
    parent_gini = gini(y)
    
    for feat in range(n_features):
        # Get unique sorted values as candidate thresholds
        thresholds = np.unique(X[:, feat])
        for thresh in thresholds:
            # Split
            left_idx = X[:, feat] <= thresh
            right_idx = X[:, feat] > thresh
            if sum(left_idx) == 0 or sum(right_idx) == 0:
                continue
            
            gini_left = gini(y[left_idx])
            gini_right = gini(y[right_idx])
            weighted_child_gini = (sum(left_idx)/n_samples)*gini_left + \
                                  (sum(right_idx)/n_samples)*gini_right
            gain = parent_gini - weighted_child_gini
            
            if gain > best_gain:
                best_gain = gain
                best_feat = feat
                best_thresh = thresh
                
    return best_feat, best_thresh, best_gain

def build_tree(X, y, depth=0, max_depth=None, min_samples_leaf=1):
    # Stopping conditions
    if (max_depth is not None and depth >= max_depth) or \
       len(y) <= min_samples_leaf or \
       len(np.unique(y)) == 1:
        leaf_value = np.bincount(y).argmax()  # majority class
        return Node(value=leaf_value)
    
    feat, thresh, gain = best_split(X, y)
    if feat is None or gain == 0:
        leaf_value = np.bincount(y).argmax()
        return Node(value=leaf_value)
    
    left_idx = X[:, feat] <= thresh
    right_idx = X[:, feat] > thresh
    
    left = build_tree(X[left_idx], y[left_idx], depth+1, max_depth, min_samples_leaf)
    right = build_tree(X[right_idx], y[right_idx], depth+1, max_depth, min_samples_leaf)
    
    return Node(feature_idx=feat, threshold=thresh, left=left, right=right)

def predict_single(x, node):
    if node.value is not None:
        return node.value
    if x[node.feature_idx] <= node.threshold:
        return predict_single(x, node.left)
    else:
        return predict_single(x, node.right)
```

**Key complexities**:
- Searching all thresholds: O(N × p × unique_values) per node.
- Depth-first recursion; stop at conditions.
- No pruning – would add cross-validation loop over `max_depth`/`min_samples_leaf`.

---

### Q23: How does random forest reduce variance compared to a single decision tree?

**Answer**:

**Variance reduction via averaging**:
- A single tree: High variance (unstable).
- Random Forest: Average of B trees (for classification: majority vote).
- Variance of average = (1/B) × avg_tree_variance × (1 + (B-1)ρ), where ρ = correlation between trees.

**Key**: **De-correlate trees** to maximize variance reduction.

**How RF decorrelates**:
1. **Bootstrap sampling**: Each tree trained on different sample (with replacement). Different data → different splits.
2. **Random feature subset**: At each split, consider only `max_features` random features (not all). Forces different trees to consider different strong predictors.

**Result**: Trees are diverse (low ρ). Averaging diverse predictions cancels out individual tree errors → lower variance.

**Mathematical**:
```
Var(average) = (σ²/B) × (1 + (B-1)ρ)
```
- If ρ = 0 (independent), variance reduces by factor B.
- If ρ > 0, reduction less effective.
- RF aims to minimize ρ via randomness.

**Trade-off**: Adding randomness ↑ bias slightly, ↓ variance significantly → net improvement.

---

### Q24: What is the difference between Gini importance and permutation importance? When would you use each?

**Answer** (expanded from mid-level):

**Gini importance (Mean Decrease Impurity)**:
- Computed as total impurity decrease from feature across all splits, normalized.
- Fast (available immediately after training).
- **Biases**:
  - Prefers high-cardinality features (more splits possible).
  - Prefers features with many categories (can create many pure leaves).
  - Correlated features share importance (both may appear less important than one would).
- **Use case**: Quick feature selection during model development; not for final reporting.

**Permutation importance**:
- Compute baseline metric (e.g., accuracy) on validation set.
- For each feature: shuffle that feature's values → recompute metric → importance = (baseline - shuffled_metric).
- **Pros**: Unbiased, measures actual predictive contribution, works for any model.
- **Cons**: Slower (requires re-predicting), requires held-out set, correlated features can show shared importance (shuffling one drops metric because other correlates carry signal → underestimates).

**When to use**:
- **Gini**: During prototyping, comparing many models quickly.
- **Permutation**: Final model interpretation, reporting to stakeholders, debugging.

**sklearn**:
```python
# Gini
tree.feature_importances_

# Permutation
from sklearn.inspection import permutation_importance
perm = permutation_importance(tree, X_val, y_val, n_repeats=10)
perm.importances_mean
```

---

### Q25: Explain the difference between CART, C4.5, and CHAID.

**Answer**:

**CART** (Classification and Regression Trees – Breiman et al., 1984):
- **Split criterion**: Gini impurity (classification) or MSE (regression).
- **Tree**: Binary splits only.
- **Handles**: Numerical and categorical (after ordering).
- **Pruning**: Cost-complexity (post-pruning).
- **Used by**: sklearn, R's `rpart`.
- **Missing values**: Surrogate splits.

**C4.5** (Quinlan, 1993):
- **Split criterion**: Information gain ratio (entropy corrected for multi-valued features).
- **Tree**: Multi-way splits for categorical; binary for continuous.
- **Handles**: Both types natively.
- **Pruning**: Error-based post-pruning ( pessimistic error estimation).
- **Missing values**: Fractional instance splitting.
- **Used by**: Weka, legacy.
- **Evolution of**: ID3 (1986).

**CHAID** (Chi-squared Automatic Interaction Detection – Kass, 1980):
- **Split criterion**: χ² test for independence (categorical targets) or F-test (regression).
- **Tree**: Multi-way splits (one per merged category).
- **Merging**: Pre-prunes by merging non-significant categories.
- **Used in**: Marketing (segmentation), survey analysis.
- **Advantage**: Statistical significance testing at each split.

**Comparison**:
- CART: Most popular in ML (sklearn).
- C4.5: Early ML, now less common.
- CHAID: Popular in social sciences/marketing.

---

### Q26: How does a decision tree handle extreme class imbalance?

**Answer**:

**Problem**: Greedy splitting pursues impurity reduction. Majority class dominates; minority samples pushed to small leaves.

**Symptoms**: Minority class recall near 0.

**Solutions**:

1. **Class weighting**:
   ```
   class_weight = 'balanced': weight_i = n_samples / (K × n_i)
   ```
   - Increases cost of misclassifying minority → splits favor minority purity.

2. **Resampling before training**:
   - **Oversample** minority (SMOTE generates synthetic samples in feature space).
   - **Undersample** majority.
   - Combined approach (SMOTEENN).

3. **Split criterion adjustment**:
   - Use **weighted Gini**:
   ```
   Gini_weighted = Σ_k (w_k × p_k × (1 - p_k))
   ```
   Or **entropy with class weights**.

4. **Adjust leaf prediction threshold**:
   - Instead of majority vote, set threshold for minority class (e.g., predict minority if > 20% of leaf samples are minority).

5. **Ensemble methods**:
   - **Balanced Random Forest**: Undersample each bootstrap.
   - **EasyEnsemble**: Train multiple trees on balanced subsets.

6. **Metric choice**:
   - Optimize **F1-score**, **PR-AUC**, **MCC** instead of accuracy.
   - Use `class_weight='balanced'` + `criterion='entropy'`.

---

### Q27: What's the computational complexity of training a decision tree? Can we scale to millions of rows?

**Answer**:

**Complexity per node**:
- For feature `j`: sort N samples O(N log N) to evaluate all thresholds (unique values). Or approximate with quantiles O(N).
- Total per node: O(p × N log N) for p features.
- Each split ≈ O(p × n_node × log n_node).

**Overall complexity**:
Worst-case (full tree, depth ~ N leaves):
- O(p × N² log N) – too expensive for large N.

**Average-case** (balanced tree, depth ~ log₂(N)):
- O(p × N log² N) or O(p × N log N) with histogram-based binning.

**Scaling to millions**:
1. **Approximate split finding**:
   - Use histogram-based binning (LightGBM) → O(p × bins × N).
   - `sklearn` doesn't have this; use `HistGradientBoostingClassifier` instead.

2. **Sample**:
   - Random subset of N (e.g., 100K) for training.
   - Or grow tree on batches (not straightforward).

3. **Distributed**:
   - Use Spark MLlib's `RandomForest` (distributed CART).
   - Use `dask-ml` or `Spark` for parallel tree building.

4. **Limit depth**:
   - `max_depth=10` → samples per node drop exponentially → complexity manageable.

**For large data**: Use **gradient boosted trees** (XGBoost, LightGBM) with approximate splits and out-of-core computing.

---

### Q28: How would you debug a decision tree that performs well on training but poorly on test?

**Answer**:

**Step-by-step diagnosis**:

1. **Quantify gap**:
   - Train accuracy: ?
   - Test accuracy: ?
   - If gap > 10–15% → suspect overfitting.

2. **Inspect tree depth**:
   ```python
   tree.get_depth()  # sklearn
   ```
   - Depth > 15 likely overfitting for small N.

3. **Cross-validation**: Use `cross_val_score` to confirm gap is reproducible, not single split artifact.

4. **Visualize tree** (if depth ≤ 5):
   ```python
   from sklearn import tree
   tree.plot_tree(tree_model, feature_names=features)
   ```
   Look for:
   - Leaves with very few samples (singleton leaves → overfit).
   - Splits on unusual features (possible leakage).

5. **Learning curves**:
   - Plot train/test score vs. training set size.
   - If test curve rises with more data, model can improve with more data.
   - If curves diverge → high variance.

6. **Feature importance sanity check**:
   - Top features should make business sense.
   - If ID-like features dominate → leakage or overfitting.

7. **Prune tree**:
   - Pre-pruning: reduce `max_depth`, increase `min_samples_leaf`.
   - Post-pruning: use `ccp_alpha` and select via CV.

8. **Check data distribution**:
   - KS-test between train/test feature distributions → covariate shift.

9. **Try simpler model** (shallow tree) → if test improves, overfitting confirmed.

10. **Ensemble**: Switch to Random Forest (often robust to overfitting).

---

### Q29: How does a decision tree compare to k-NN?

**Answer**:

| Dimension | Decision Tree | k-Nearest Neighbors |
|-----------|---------------|---------------------|
| **Model type** | Eager (builds model upfront) | Lazy (stores all data) |
| **Decision boundary** | Axis-aligned rectangles | Smooth, piecewise linear (Voronoi cells) |
| **Training complexity** | O(p × N log N) | O(1) – just store data |
| **Prediction complexity** | O(depth) ~ O(log N) | O(N × p) – scan all training points |
| **Memory** | Small (tree nodes) | Large (store all training data) |
| **Interpretability** | High (rules) | Low (no explicit model) |
| **Feature scaling** | Not needed | Required (distance-based) |
| **Handles mixed types** | Yes (categorical splits) | No (needs numeric distance) |
| **Missing values** | Built-in surrogate | Requires imputation |
| **Non-linearity** | Captures stepwise | Naturally non-linear |
| **Robust to outliers** | Moderately (local splits) | Sensitive (affects neighbors) |

**When choose tree**: Need interpretability, fast predictions, mixed data types.

**When choose k-NN**: Small dataset, local patterns matter, little training time available.

---

### Q30: Explain the concept of "weak learner" in context of decision trees.

**Answer**:

**Weak learner**: A classifier that performs **slightly better than random guessing** (error < 0.5, but only marginally).

**Decision tree as weak learner**:
- A **shallow tree** (depth 1–3, called "decision stump" when depth=1) is a weak learner.
- Example: depth-1 tree splits on one feature → simple rule; accuracy maybe 55–60% on hard problem → weak.

**Why weak learners matter**:
- **Boosting algorithms** (AdaBoost, Gradient Boosting) combine many weak learners sequentially, each correcting previous errors.
- **Random Forest** uses **stronger** trees (deep, often overfitted) but averages them (variance reduction).

**Example**: AdaBoost with decision stumps:
- Iteration 1: Train stump → get weak classifier h1.
- Iteration 2: Increase weights of misclassified samples → train new stump h2 focusing on hard examples.
- Final: Weighted vote of many stumps → strong ensemble.

**Key insight**: Many weak models combined intelligently → strong model.

---

## Staff Engineer Level

### Q31: How would you design a production-ready decision tree serving system?

**Answer**:

**Components**:

1. **Model training pipeline**:
   - Data validation (schema, missing values, type checks).
   - Feature engineering (consistent between train/serve).
   - Hyperparameter tuning (`max_depth`, `min_samples_leaf`) via cross-validation.
   - Model persistence: `joblib.dump(tree, 'tree.pkl')` or **ONNX** format (cross-language).

2. **Model serving**:
   - **Stateless service**: Load tree structure in memory; prediction = tree traversal O(depth).
   - Implement in **C++/Rust** for sub-millisecond latency, or use sklearn with **serialization**.
   - **Alternative**: Export as **rule engine** (if-else statements) – language-agnostic.

3. **Scalability**:
   - Single model: Lightweight, can serve thousands QPS on single CPU core.
   - No batch dependency – trivially parallelizable.

4. **Monitoring**:
   - Prediction distribution drift (KS-test).
   - Feature distribution drift (PSI).
   - Accuracy on labeled stream (delayed labels).
   - Latency monitoring.

5. **A/B Testing**:
   - Serve old vs. new tree via feature flag.
   - Track business metrics.

6. **Explainability**:
   - Export tree as **DOT/Graphviz** for visualization.
   - Generate **human-readable rules** per prediction.
   - Record path through tree in logs for audit.

7. **Update strategy**:
   - Retrain schedule (nightly/weekly).
   - Canary rollout: 1% → 10% → 100%.

**Trade-offs vs. ensemble**: Single tree simpler, slower to retrain, but less accurate. Only choose for interpretability requirements.

---

### Q32: How would you ensure fairness in a decision tree model?

**Answer**:

**Problem**: Tree may learn discriminatory patterns from biased data.

**Example**: Income threshold split that disproportionately rejects minority applicants.

**Detection**:
1. **Disparate impact check**:
   - Compute selection rate (positive prediction rate) per protected group.
   - 80% rule: adverse impact ratio < 0.8 indicates bias.
2. **Fairness metrics**:
   - Demographic parity: P(Ŷ=1|group) equal.
   - Equal opportunity: P(Ŷ=1|Y=1, group) equal (equal TPR).
   - Equalized odds: Both TPR and FPR equal across groups.
3. **Partial dependence** by group: Does feature effect differ?

**Mitigation**:

1. **Pre-processing**:
   - Remove protected attribute and proxies (e.g., zip code → race).
   - Re-weight training samples to balance groups.

2. **In-processing**:
   - Add fairness constraints to split criterion (modify impurity to penalize disparate impact).
   - **FairGBM** (gradient boosting with fairness loss) – similar for trees.
   - Use `AIF360` toolkit to adversarially debias.

3. **Post-processing**:
   - Adjust thresholds per group (reject option classification).
   - Calibrate predictions to equalize TPR/FPR.

4. **Interpretability leverage**:
   - Tree's explicit rules allow auditing: "Which splits disproportionately affect group X?"
   - Identify problematic splits → manually adjust or prune.

5. **Diverse data**: Ensure training data representative.

**Production**: Monitor fairness metrics continuously; trigger review if disparity exceeds threshold.

---

### Q33: Compare decision trees with linear models for interpretability. Which is more interpretable and why?

**Answer**:

**Decision Tree Interpretability**:
- **Pros**:
  - **Visual**: Can draw entire tree (if shallow).
  - **Rule-based**: IF-THEN statements intuitive.
  - **Feature reasoning**: Clear path shows which features used and in what order.
  - **Local interpretability**: For a given prediction, trace path (counterfactuals: "what minimal change flips prediction?").
- **Cons**:
  - Deep trees (>10 levels) become unreadable (combinatorial rules).
  - Many trees (RF/GBM) = black box.
  - Interactions implicit, not explicit coefficients.

**Linear Model Interpretability**:
- **Pros**:
  - **Global**: Coefficients indicate feature direction and magnitude universally.
  - **Simple**: y = w·x + b – easy to explain.
  - **Standardized**: Coefficients comparable if features scaled.
  - **SHAP values** simple for linear models (exact contribution = w_i × x_i).
- **Cons**:
  - Assumes linearity – may miss complex interactions.
  - Local explanations straightforward (just weighted sum), but global simplified.

**Comparison**:

| Aspect | Tree (shallow) | Linear |
|--------|----------------|--------|
| Global understanding | Rule list (if many rules → complex) | Coefficient list |
| Local explanation | Path through tree (conditions) | Weighted sum (easy) |
| Non-linear effects | Easy (multiple splits on same feature) | Need polynomial features |
| Interactions | Automatic (different paths for different feature combos) | Explicit interaction terms needed |
| Trust | High if tree small | High if features meaningful |

**Verdict**: 
- **Depth ≤ 4** tree: More interpretable than linear model (business users follow branches).
- **Linear model**: More interpretable globally (single equation) than deep tree.

**Best of both**: **Generalized additive model (GAM)** – feature-wise smooth functions, remains interpretable.

---

### Q34: How would you explain why a specific sample got a certain prediction from a decision tree?

**Answer**:

**Method 1: Trace path through tree** (best for shallow trees) – give exact rules.

**Example**: 
```
Sample: Age=32, Income=$45K
Path:
1. Root: Income ≤ 50K? → Yes (go left)
2. Node: Age ≤ 35? → Yes (go left)
3. Leaf: 85% Class 0 → Predict Class 0

Explanation: "Because income is under $50K and age is under 35, the model predicts churn probability 15%."
```

**Method 2: Feature contribution (tree SHAP)** – works for deep trees.

For each feature `i`:
```
Contribution_i = average change in prediction when conditioning on feature_i's value
```
Sum of contributions + base rate = final prediction.

**Example** (via SHAP):
```
Base rate (average): 0.5 default risk
+ Income > $100K: -0.3 (reduces risk)
+ Age < 25: +0.2 (increases risk)
+ No delinquencies: -0.4
= Final: 0.0 (very low risk)
```

**Method 3: Contrastive explanation** – "What minimal change would flip prediction?"
- Find nearest leaf of opposite class.
- Show which features differ.

**Answer structure for stakeholder**:
1. **Which path**: "The sample went down the left branch at the first three nodes..."
2. **Key factors**: "The two most important factors were [Feature A] and [Feature B] because..."
3. **Confidence**: "The model is 80% confident based on the 50 similar cases in that leaf."
4. **Actionable insight**: "To improve odds, increase [Feature A] above threshold X."

---

### Q35: What are the theoretical properties of decision trees (consistency, convergence)?

**Answer**:

**Consistency** (as N→∞, tree predictor → Bayes optimal classifier under conditions):

**Conditions**:
1. Tree depth `d_N` → ∞ as N → ∞.
2. `d_N` grows slowly: `d_N = o(log N)` (sub-logarithmic).
3. Cell diameter → 0 (partition becomes fine enough).
4. Number of samples per leaf → ∞ (enough data per region).

**Under these conditions**, decision tree (with appropriate split criterion) is **universally consistent** – converges to Bayes risk.

**Rate of convergence**:
- For `d_N` ~ log₂(N), excess risk ~ O(N^{-(β/(2β+d))}) where β = smoothness of decision boundary.
- Not fast – trees are not minimax optimal.

**Practical takeaway**:
- With enough data, sufficiently deep but pruned trees approach optimal.
- However, **greedy splitting** not optimal – may not achieve theoretical optimum because split choices are locally optimal not global.
- **Random Forest** improves convergence (averaging variance).

**In practice**: Trees work well but require careful tuning; not theoretically optimal like SVMs with proper kernel.

---

## Cheat Sheet – Quick Recall

| Concept | Key Point |
|---------|-----------|
| Splitting criterion | Gini (fast) or entropy (slightly more balanced) |
| Stopping criteria | max_depth, min_samples_leaf, min_impurity_decrease |
| Overfitting sign | Train >> test accuracy, deep tree |
| Fix overfitting | Prune (pre or post), increase min_samples_leaf, limit depth |
| Feature importance | Gini (fast, biased) vs. permutation (accurate, slow) |
| Handle imbalance | class_weight='balanced', resampling, F1/PR-AUC |
| Missing values | Send down both branches (weighted) |
| Pruning | Cost-complexity (ccp_alpha) – prune weakest branches |
| Tree depth | Start 3–5, increase if underfit, CV to tune |
| Interpretability | Shallow tree: trace path; Deep tree: use SHAP or surrogate |

---

**Final interview tip**: For decision tree questions, always connect theory to practical sklearn parameters. Mention `max_depth`, `min_samples_leaf`, `class_weight`, `criterion`, `ccp_alpha`. For senior roles, discuss ensemble integration (RF, GBM) and production concerns (latency, monitoring).
