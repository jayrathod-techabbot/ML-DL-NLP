# Decision Tree Regressor: Interview Questions (Junior → Staff Level)

## Fundamental Concepts (Questions 1–10)

**Q1. What is the splitting criterion for a Decision Tree Regressor? How does it differ from classification?**
- **Answer**: Regression uses **variance reduction** (MSE minimization), classification uses **Gini impurity** or entropy. Regression minimizes squared error within leaves; classification maximizes class purity.

**Q2. What value is predicted at a leaf node in a regression tree?**
- **Answer**: **Mean** of all target values in that leaf (minimizes SSE). Alternatively, **median** can be used to minimize absolute error and be robust to outliers.

**Q3. Why do Decision Trees tend to overfit regression problems?**
- **Answer**: Trees can grow until each leaf contains 1 sample (zero training error), memorizing noise. They have **low bias, high variance**; small data changes produce completely different trees. No inherent regularization without constraints.

**Q4. What is cost-complexity pruning (ccp_alpha) and why is it used?**
- **Answer**: Post-pruning that minimizes `SSE(T) + α × |leaves|`. Balances fit (low SSE) with complexity (fewer leaves). Higher `ccp_alpha` prunes more aggressively, reducing overfitting.

**Q5. How does a regression tree handle a continuous target variable?**
- **Answer**: Target values are grouped by feature splits; leaf prediction = mean of continuous values in that region. Splits chosen to maximize variance reduction, effectively partitioning ℝ into intervals with homogeneous target distributions.

**Q6. What is the difference between splitting on MSE vs. MAE in regression trees?**
- **Answer**: **MSE** (default) squares residuals → penalizes large errors, sensitive to outliers. **MAE** uses absolute errors → robust to outliers, but optimization harder (median instead of mean). Trees typically use MSE because it's differentiable and squares amplify bad predictions for focus.

**Q7. How would you perform residual analysis after fitting a Decision Tree Regressor?**
- **Answer**: Plot residuals `(y_true - y_pred)` vs. predicted values. Check for: (a) random scatter (homoscedasticity), (b) funnel patterns (heteroscedasticity), (c) U-shapes (missing non-linearity), (d) clusters (outliers). Ideal: mean 0, constant variance, no patterns.

**Q8. What is the main limitation of Decision Trees for extrapolation?**
- **Answer**: Trees predict **constant values** within each leaf region; they cannot extrapolate trends beyond the training range of features. Outside observed x range, prediction = mean of the most extreme leaf, not following any learned slope or pattern.

**Q9. How does a regression tree compare to linear regression?**
- **Answer**: Trees are **non-parametric**, capture non-linear interactions, robust to outliers (sort of), handle mixed types. Linear regression assumes linearity, sensitive to outliers, but extrapolates well, provides confidence intervals, and is more statistically efficient if linearity holds. Trees are more flexible but higher variance.

**Q10. When would you choose a Decision Tree Regressor over other regression models?**
- **Answer**: When you need **interpretability** (clear rules), data has **non-linear relationships + interactions**, features are **mixed types** (categorical + numeric), or you need **robustness to outliers** (with MAE splitting). Also good for baseline or when monotonicity not required. Avoid for extrapolation tasks.

---

## Technical Deep Dive (Questions 11–20)

**Q11. Derive the optimal leaf prediction for MSE loss. Why is it the mean?**
- **Answer**: Leaf prediction ŷ minimizes Σᵢ (yᵢ − ŷ)². Derivative d/dŷ = −2Σ(yᵢ − ŷ) = 0 → Σyᵢ − n·ŷ = 0 → ŷ = (1/n)Σyᵢ (mean). Mean is L2 minimizer.

**Q12. How is feature importance computed in sklearn's DecisionTreeRegressor?**
- **Answer**: Importance(f) = Σ over nodes split on f of [ (n_node / n_total) × (impurity_reduction) ], where impurity = variance (MSE). Normalized to sum 1.0. Reflects total MSE decrease contributed by splits using that feature.

**Q13. Explain the difference between pre-pruning and post-pruning. Which does sklearn use?**
- **Answer**: **Pre-pruning** stops growth early via `max_depth`, `min_samples_split`, etc. **Post-pruning** grows full tree then prunes back using cost-complexity (`ccp_alpha`). sklearn primarily supports **post-pruning** via `cost_complexity_pruning_path` + `ccp_alpha`.

**Q14. What is the mathematical objective function during tree growth for regression?**
- **Answer**: At each node, find split `s` maximizing: `Var(parent) − (n_left/n)Var(left) − (n_right/n)Var(right)`. Equivalent to maximizing reduction in Sum of Squared Errors (SSE).

**Q15. How does a regression tree produce prediction intervals?**
- **Answer**: By storing **sample quantiles** (e.g., 5th, 95th percentile) at each leaf. New prediction gets interval based on leaf's distribution. Width reflects local uncertainty (heteroscedasticity captured naturally).

**Q16. What is the R² score for regression trees and how is it interpreted?**
- **Answer**: R² = 1 − (SS_res / SS_tot). sklearn's `score()` returns R². R² = 1: perfect fit; 0: predicts mean always; negative: worse than mean predictor. Can be artificially high on training due to overfitting.

**Q17. Why can't regression trees extrapolate beyond the training range of features?**
- **Answer**: Prediction depends solely on which leaf the sample falls into, determined by feature thresholds. If all training x < threshold, any x > threshold goes to same leaf → same constant prediction. No learned functional form (like slope) to project.

**Q18. How would you handle a highly skewed target (e.g., house prices)?**
- **Answer**: Apply **log transformation**: `log(y)` before training. Makes distribution more symmetric, stabilizes variance (reduces heteroscedasticity). Predictions back-transformed via `exp()`, giving geometric mean. Alternatively use quantile regression trees.

**Q19. Can regression trees handle multi-output regression (multiple targets)? How?**
- **Answer**: Yes. `DecisionTreeRegressor` supports multi-output. Tree structure (splits) is learned once for all targets. At each leaf, **mean computed separately per target** (vector of means). Captures correlations if targets related; otherwise consider separate trees per target.

**Q20. How does a regression tree deal with missing values in features?**
- **Answer**: sklearn does **not** handle missing values natively; must impute beforehand (mean/median). Some implementations (XGBoost) learn sentinel direction for missing values. Strategy: impute, or add missing indicator feature, or use tree variant that sends missing samples down both branches weighted by proportion.

---

## Troubleshooting & Model Diagnostics (Questions 21–25)

**Q21. Your tree has training R² = 0.99 but test R² = 0.3. What's wrong and how to fix it?**
- **Answer**: Severe **overfitting**. Fixes: increase `max_depth` restriction, increase `min_samples_leaf`, use `ccp_alpha` for pruning, reduce `max_features`, or switch to ensemble (Random Forest, Gradient Boosting). Always use cross-validation to tune these.

**Q22. Residual plot shows funnel shape (variance increases with predicted value). What does this indicate and what to do?**
- **Answer**: **Heteroscedasticity** — errors not constant variance. Remedies: log-transform target, use weighted regression (weights inversely proportional to variance), or model heteroscedasticity explicitly (e.g., two-stage model). Trees somewhat robust but residual pattern indicates unmodeled structure.

**Q23. Residual plot shows U-shaped curve (systematic under/over-prediction at extremes). What's happening?**
- **Answer**: Model missing **non-linearity** — tree may not have enough depth or splits to capture curvature. Increase `max_depth` or engineer features. Alternatively, use ensemble of trees (better approximates smooth functions) or transform features (polynomial, splines).

**Q24. Feature importance shows one feature dominates (95%). Is that good or bad? What to check?**
- **Answer**: Could indicate **leakage** (feature contains target info) or genuinely strong predictor. Check: correlation between feature and target, data leakage (e.g., target accidentally included), or feature with many levels/cardinality creating many splits. If legitimate, fine; if leakage, remove feature.

**Q25. Tree predicts the same value for many samples across wide feature ranges. Why?**
- **Answer**: Tree may be **underfitting** (too shallow, high `min_samples_leaf`, aggressive pruning). Or feature not predictive. Solution: decrease constraints (increase depth, reduce min_samples), add more features, or try more powerful model (ensemble).

---

## Advanced & Comparative (Questions 26–30)

**Q26. How would you implement monotonic constraints in a regression tree?**
- **Answer**: sklearn doesn't support natively. Use XGBoost/LightGBM with `monotone_constraints` parameter (+1/-1 per feature). Without specialized library, pre-prune splits violating monotonicity (reject splits that decrease mean in positive direction). Alternatively, isotonic regression post-processing.

**Q27. Compare regression tree to Random Forest and Gradient Boosting.**
- **Answer**: Single tree = **high variance, interpretable**. Random Forest = **bagged trees**, reduces variance, averages predictions → smoother, more accurate, less interpretable. Gradient Boosting = **sequentially fitted residuals**, often best accuracy but prone to overfitting if not tuned. Both ensembles mitigate single-tree instability.

**Q28. What is the difference between using mean vs. median at leaf nodes? When to prefer median?**
- **Answer**: Mean minimizes **MSE** (L2), median minimizes **MAE** (L1). Prefer median when **outliers present** (robust), error distribution heavy-tailed, or when minimizing absolute deviations is business requirement. Note: splitting on MSE still common even with median leaves (inconsistent but works).

**Q29. How would you tune a regression tree using cross-validation? Which hyperparameters are most important?**
- **Answer**: Use `GridSearchCV` or `RandomizedSearchCV`. Key params:
  1. `max_depth` (controls complexity)
  2. `min_samples_leaf` (prevents tiny leaves)
  3. `ccp_alpha` (post-pruning strength)
  4. `max_features` (random subspace for variance reduction)
  Use CV score (neg RMSE or R²) to select best. Smaller `max_depth` and larger `min_samples_leaf` reduce overfitting.

**Q30. A tree with `max_depth=5` performs worse than `max_depth=3` on validation. Why might this happen and what would you do?**
- **Answer**: Deeper tree may **overfit** training data, capturing noise. Solution: use pruning (`ccp_alpha`), increase `min_samples_leaf`, or choose depth=3. Alternatively, data may have **irrelevant features** — deeper tree splits on noise. Consider feature selection or `max_features` restriction to force more robust splits.

---

## Scenario-Based Questions

**Q31. How would you detect if your regression tree is suffering from heteroscedasticity?**
- **Answer**: Plot residuals vs. predicted values. Funnel/megaphone pattern (residual spread increasing with prediction) indicates heteroscedasticity. Also perform Breusch-Pagan test. Trees somewhat robust but residual patterns indicate unmodeled variance structure.

**Q32. Your target variable spans several orders of magnitude (e.g., salaries). How would you preprocess it before using a regression tree?**
- **Answer**: Apply **log transformation** to make distribution more symmetric and stabilize variance. Train on log(y), predict log(ŷ), then exponentiate for final prediction. Note introduces bias (Duan's smearing correction if needed). Alternatively use quantile regression trees.

**Q33. How would you handle a categorical feature with 1000 unique values?**
- **Answer**: Avoid one-hot (1000 columns → sparse, overfitting). Use **target encoding** (mean y per category, with cross-validation to avoid leakage), or **hashing trick**, or group rare categories into "Other". Trees can handle ordinal-encoded category but may create arbitrary splits — target encoding typically better.

**Q34. Can you use a regression tree for time series forecasting? What are the challenges?**
- **Answer**: **Possible but not ideal**. Challenges: (1) Trees don't naturally handle temporal dependencies/lags, (2) No extrapolation — future time index beyond training range → constant prediction, (3) Autocorrelation ignored unless engineered features (lags, rolling stats) added. Better: ARIMA, Prophet, or recurrent neural nets for pure time series.

**Q35. How would you explain a regression tree's prediction for a specific sample to a non-technical stakeholder?**
- **Answer**: "The model applied a series of simple rules: if Feature A > threshold, then if Feature B < threshold, etc. Following these rules, the sample landed in a group of similar historical cases. The predicted value is the average outcome of those similar cases." Use tree visualization or decision rule extractor.

---

## Coding & Implementation (Questions 36–40)

**Q36. Write sklearn code to fit a regression tree with post-pruning using ccp_alpha.**
```python
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV

tree = DecisionTreeRegressor(random_state=42)
path = tree.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas = path.ccp_alphas

param_grid = {'ccp_alpha': ccp_alphas[:-1]}  # exclude max (single leaf)
grid = GridSearchCV(tree, param_grid, cv=5, scoring='neg_mean_squared_error')
grid.fit(X_train, y_train)
best_tree = grid.best_estimator_
```

**Q37. How would you extract and visualize the tree structure?**
```python
from sklearn import tree
import matplotlib.pyplot as plt

plt.figure(figsize=(20,10))
tree.plot_tree(best_tree, feature_names=feature_names,
               filled=True, rounded=True, proportion=True)
plt.show()

# Or export as text
print(tree.export_text(best_tree, feature_names=feature_names))
```

**Q38. How to compute feature importance manually for a given tree?**
```python
def compute_importance(estimator):
    n_nodes = estimator.tree_.node_count
    children_left = estimator.tree_.children_left
    children_right = estimator.tree_.children_right
    feature = estimator.tree_.feature
    impurity = estimator.tree_.impurity  # variance for regression
    n_node_samples = estimator.tree_.n_node_samples

    importance = np.zeros(estimator.n_features_in_)
    for i in range(n_nodes):
        if children_left[i] != children_right[i]:  # internal node
            impurity_decrease = (impurity[i] * n_node_samples[i] -
                                impurity[children_left[i]] * n_node_samples[children_left[i]] -
                                impurity[children_right[i]] * n_node_samples[children_right[i]])
            importance[feature[i]] += impurity_decrease

    return importance / importance.sum()
```

**Q39. Write a function to predict with 90% prediction intervals from a trained tree (store quantiles during training).**
```python
class QuantileTreeRegressor:
    def __init__(self, **kwargs):
        self.tree = DecisionTreeRegressor(**kwargs)
        self.leaf_quantiles = {}

    def fit(self, X, y, quantiles=[0.05, 0.5, 0.95]):
        self.tree.fit(X, y)
        leaf_ids = self.tree.apply(X)
        for leaf in np.unique(leaf_ids):
            mask = (leaf_ids == leaf)
            self.leaf_quantiles[leaf] = np.quantile(y[mask], quantiles)

    def predict_interval(self, X, q_idx=0):
        leaf_ids = self.tree.apply(X)
        return np.array([self.leaf_quantiles[l][q_idx] for l in leaf_ids])
```

**Q40. How to handle a regression problem with 1 million samples? Is a single tree feasible?**
- **Answer**: Single tree O(n_samples × n_features × depth) training complexity; feasible with 1M samples if `max_depth` limited. But **overfitting risk** high on large data without strong regularization. Better: **Random Forest** or **Gradient Boosting** with subsampling. Use `max_depth=10-15`, `min_samples_leaf=100+`, joblib parallelization, or incremental learning (`partial_fit`) not available in sklearn trees. Consider **histogram-based** implementations (LightGBM) for speed.

---

## Conceptual Understanding

**Q41. Why is variance reduction equivalent to minimizing SSE?**
- **Answer**: Variance = SSE / n. Since n fixed at node, maximizing variance reduction ⇔ maximizing SSE reduction. SSE(parent) − (SSE(left) + SSE(right)) maximization equivalent.

**Q42. What does a "pure" leaf mean in regression?**
- **Answer**: All target values in leaf are identical → variance = 0. Rare unless noise-free data or leaf size = 1. Perfect prediction for those samples but likely overfit.

**Q43. Why are trees considered non-parametric?**
- **Answer**: They don't assume a fixed functional form (like linear `y = βX + ε`). Splits determined by data, number of parameters (structure + leaf values) not fixed beforehand; grows with data complexity.

**Q44. What is the bias-variance tradeoff in regression trees?**
- **Answer**: **Shallow tree** (low depth): high bias (underfit), low variance (stable). **Deep tree**: low bias (fits training well), high variance (unstable predictions). Optimal depth balances both; pruning reduces variance at cost of slight bias increase.

**Q45. Can regression trees capture interactions between features? If yes, how?**
- **Answer**: **Yes** — hierarchical splits naturally capture interactions. A split on feature B only explored within region defined by feature A's split → conditional dependence = interaction. Example: "if age>30 then income matters" encoded by tree structure.

**Q46. Why is MSE preferred over MAE as splitting criterion despite outlier sensitivity?**
- **Answer**: MSE is **differentiable**, has unique minimum (mean), penalizes large errors more (often desirable), and easier to compute incrementally. MAE non-differentiable at median, requires sorting or approximate methods. But MAE splits possible with specialized algorithms.

**Q47. How does max_features help reduce variance in regression trees?**
- **Answer**: Randomly subset features at each split (like Random Forest). Forces diversity among splits → tree less correlated with any one noisy feature → lower variance. Trade-off: may miss best split if restricted too much.

**Q48. What happens if all features are continuous vs. all categorical in a regression tree?**
- **Answer**: Continuous: threshold splits (x < threshold). Categorical: binary splits on category sets ( sklearn uses **one-hot-like** approach: left = subset of categories). Many-level categoricals can overfit; better to target encode or limit splits.

**Q49. Explain why trees are invariant to monotonic transformations of features.**
- **Answer**: Because splits only depend on **ordering** of feature values (x < threshold). Monotonic transformation preserves order → same split points (on transformed scale) → same tree structure after inverse transform mapping. Only scales change, not splits.

**Q50. How would you validate a regression tree model?**
- **Answer**: Use **k-fold cross-validation** (or holdout). Track metrics: RMSE, MAE, R² on validation folds. Plot learning curves (train/test error vs. training size). Residual analysis. Compare to baseline (mean predictor). Ensure no data leakage (time series: time-based splits).

---

## Summary of Key Takeaways

**Core Mechanics**:
- Split on variance reduction (MSE)
- Leaf = mean target
- Greedy top-down induction
- Natural handling of non-linearity & interactions

**Weaknesses**:
- Overfitting (requires pruning)
- Discontinuous predictions
- Poor extrapolation
- High variance (use ensembles)
- Unstable (data perturb → different tree)

**Mitigations**:
- Pre-pruning: `max_depth`, `min_samples_leaf`
- Post-pruning: `ccp_alpha`
- Ensembles: Random Forest, Gradient Boosting
- Feature engineering (lags, transformations)

**When to Use**:
- Interpretability critical
- Mixed data types
- Non-linear, interactive effects
- Baseline model before ensembles

These questions cover fundamentals through advanced edge cases, suitable for junior to staff-level interviews on regression trees.
