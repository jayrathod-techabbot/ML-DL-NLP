# Decision Tree – Evaluation Metrics

## Metric Definitions & Mathematical Formulas

### Core Metrics for Classification Trees

Decision Trees, like all classifiers, are evaluated using the same classification metrics. However, tree-specific considerations affect metric interpretation.

---

### 1. Accuracy
```
Accuracy = (TP + TN) / Total
```
**Tree-specific notes**:
- Trees can **overfit** → high training accuracy, lower test accuracy.
- Always evaluate on **validation/test set**, not training set.
- Use ** pruning** (pre- or post-pruning) to improve generalization.

**When accuracy lies**: Deep trees often memorize noise → artificially high training accuracy.

---

### 2. Gini Impurity (Training Metric)
Not a test metric, but used during training:
```
Gini(t) = 1 - Σ_k p_k²
```
where `p_k` is proportion of class k at node t.

**Used for**: Splitting criterion (CART algorithm). Lower Gini → purer node.

**Note**: Gini impurity at root vs. leaves shows **information gain**.

---

### 3. Information Gain (Entropy Reduction)
```
Entropy(t) = - Σ_k p_k log₂(p_k)
Information Gain = Entropy(parent) - [weighted avg] Entropy(children)
```
**Tree-specific**: Maximizing information gain determines splits.

**Effect on metrics**: Splits that maximize information gain don't always optimize test F1/AUC; can overfit.

---

### 4. Cross-Entropy Loss (Deviance)
```
Cross-Entropy = - Σ_i Σ_k y_ik log(p_ik)
```
where:
- `y_ik` = 1 if sample i is class k, else 0
- `p_ik` = predicted probability for sample i, class k

**Tree-specific**: Often reported by sklearn (`log_loss` on test set). Lower deviance → better fit.

---

### 5. Misclassification Error
```
Error = 1 - Accuracy
```
**Tree-specific**: Used as stopping criterion (stop splitting when error reduction < ε).

---

### 6. ROC-AUC & PR-AUC
**Tree-specific behavior**:
- Trees produce **step-function** probability estimates (discrete jumps at split boundaries).
- This can lead to **poorly calibrated probabilities** ( Platt scaling recommended).
- AUC still valid as it measures ranking quality.

**Scoring**: Each leaf node assigns class probability = proportion of training samples of that class in leaf.

---

### 7. Feature Importance (Tree-Specific Metric)
```
Importance(f) = Σ_{nodes using f} (N_node / N_total) × Δ_impurity
```
where `Δ_impurity` is improvement in Gini/entropy from that split.

**Interpretation**: Sum of impurity decreases across all splits using feature f, normalized.

**Critical**: Compare features within same tree; not comparable across different trees or datasets.

**Alternative**: **Permutation importance** – more reliable, model-agnostic:
```python
from sklearn.inspection import permutation_importance
result = permutation_importance(tree, X_test, y_test, n_repeats=10)
```

---

## Metric Hierarchy for Decision Trees

```
Primary (Business): Cost-sensitive metric (e.g., weighted F1)
  ↓
Validation: AUC / F1 on holdout set
  ↓
Training: Gini/entropy (for split quality)
  ↓
Complexity control: Tree depth, min_samples_leaf (to prevent overfit)
```

---

## Multi-Class Extension

For K > 2 classes:
- Gini: `Gini = 1 - Σ_{k=1}^K p_k²`
- Entropy: `H = - Σ_{k=1}^K p_k log(p_k)`
- Metrics computed macro/micro/weighted as before.

---

## Practical Implementation (Scikit-learn)

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             log_loss, confusion_matrix, classification_report)

# Train (watch max_depth to avoid overfitting)
tree = DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, random_state=42)
tree.fit(X_train, y_train)

# Predict
y_pred = tree.predict(X_test)
y_proba = tree.predict_proba(X_test)[:, 1]  # binary

# Metrics
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)
ll = log_loss(y_test, y_proba)
cm = confusion_matrix(y_test, y_pred)

# Feature importance
importances = tree.feature_importances_
```

---

## Key Differences from Logistic Regression

| Aspect | Decision Tree | Logistic Regression |
|--------|--------------|---------------------|
| Decision boundary | Axis-aligned splits (non-linear) | Linear |
| Probabilities | Proportion in leaf (step-wise) | Smooth sigmoid |
| Overfitting | High (needs pruning) | Low (with regularization) |
| Interpretability | Simple tree (depth ≤ 5) | Coefficients (linear) |
| Feature scaling | Not needed | Required |
| Handling missing | Can split on missingness | Must impute |

---

## Summary Table

| Metric | Range | Tree-Specific Notes |
|--------|-------|---------------------|
| Accuracy | [0, 1] | Training accuracy misleading if deep tree |
| Gini impurity | [0, 0.5] | Used for splitting; 0 = pure node |
| Entropy | [0, 1] | Alternative splitting criterion |
| Log loss | [0, ∞) | Probabilities less calibrated |
| AUC | [0.5, 1] | Ranking valid despite step probabilities |
| Feature importance | [0, 1] | Gini importance; can be biased toward high-cardinality features |

---

## Next Steps

- See `ASCII_DIAGRAMS.md` for tree structure visualization.
- See `EDGE_CASES.md` for pitfalls specific to tree-based models.
- See `INTERVIEW.md` for interview questions.
