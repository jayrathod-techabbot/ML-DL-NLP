# XGBoost Interview Questions
## 30 Questions from Junior to Staff Level

---

## SECTION A: Junior Level (Questions 1–10)

### 1. What is the difference between bagging and boosting?
Bagging (Bootstrap Aggregating) trains models in **parallel** on random subsets of data and averages predictions (e.g., Random Forest). Boosting trains models **sequentially**, each correcting errors of previous ones. Boosting typically achieves higher accuracy but is more prone to overfitting. Random Forest: low variance, high bias. XGBoost: high variance, low bias (with proper regularization).

### 2. What is gradient boosting in simple terms?
Gradient boosting builds an ensemble of weak learners (usually decision trees) one at a time. Each new tree is trained to predict the **residual errors** (gradient) of the previous ensemble, gradually reducing overall error. Imagine a team where each member focuses on fixing the mistakes of all prior members.

### 3. What does n_estimators control?
`n_estimators` sets the number of boosting rounds (trees) to build. More trees = more model capacity and usually better performance up to a point, after which validation error increases (overfitting). The optimal value is found via early stopping or cross-validation.

### 4. What is the learning rate (eta) and why is it important?
`eta` (learning rate) shrinks each tree's contribution by a factor η ∈ [0, 1]. Smaller eta makes boosting more conservative, requiring more trees but often yielding better generalization and reduced overfitting. Larger eta speeds up training but risks missing the optimum. Rule of thumb: lower eta (0.01–0.1) with higher n_estimators typically yields best performance.

### 5. What does max_depth control?
`max_depth` sets the maximum depth of each decision tree. Deeper trees capture more complex interactions but overfit faster. Typical values: 3–10. Shallow trees (depth 3–5) act as weak learners; deeper trees (6–10) are stronger but need more regularization.

### 6. What is early stopping and why do we use it?
Early stopping monitors validation metric during training and halts when it stops improving for N consecutive rounds (`early_stopping_rounds`). It prevents overfitting by stopping before the model memorizes noise, automatically selects optimal `n_estimators`, and saves time. Implementation: provide `eval_set` with validation data; XGBoost tracks metric and stops.

### 7. How does XGBoost handle missing values?
XGBoost natively handles missing values by learning a **default direction** for missing data at each split during training. For a given split condition (e.g., `age ≤ 35`), XGBoost determines whether missing `age` values should go left or right based on which direction yields higher gain. No imputation needed, just pass `np.nan` for missing entries.

### 8. What is the purpose of scale_pos_weight?
`scale_pos_weight` addresses class imbalance in binary classification by weighting the positive class gradient/hessian. Set to `negative_count / positive_count`. Higher value makes model penalize mistakes on positive class more heavily, improving recall on minority class. Essential when positive class < 20% of data.

### 9. What is the difference between gain and weight feature importance?
- **Gain**: Average improvement in accuracy (loss reduction) when feature used in a split. Measures predictive contribution.
- **Weight**: Number of times feature appears in splits across all trees. Measures frequency of use but not quality.
Gain is generally more meaningful; weight can be misleading (high-cardinality features get more splits).

### 10. When would you choose XGBoost over Random Forest?
XGBoost when:
- Need highest possible accuracy
- Dataset is large and structured
- Want probability outputs
- Can invest time in hyperparameter tuning
- Have class imbalance (scale_pos_weight)
Random Forest when:
- Need quick, robust baseline
- Limited tuning time
- Want built-in uncertainty estimates (via bagging)
- Dataset very noisy (RF more robust to noise)

---

## SECTION B: Mid Level (Questions 11–20)

### 11. Derive the objective function with regularization. What is the role of lambda and alpha?
Objective: `Obj = Σᵢ L(yᵢ, ŷᵢ) + Σₖ Ω(fₖ)` where `Ω(f) = γT + ½ λ Σⱼ wⱼ² + α Σⱼ |wⱼ|`. Lambda (L2) prevents leaf weights from growing too large, smoothing predictions. Alpha (L1) promotes sparsity by driving some leaf weights to exactly zero, performing feature selection at tree level. Both reduce overfitting but alpha also yields more interpretable sparse models.

### 12. How does XGBoost compute the optimal leaf weights?
For each candidate leaf, sum gradients (G) and hessians (H) over training instances that would fall into that leaf. Optimal weight w* = -G / (H + λ) derived from setting derivative to zero. This is a **closed-form Newton step** using second-order approximation, making split evaluation computationally efficient.

### 13. Explain the split finding algorithm. How does XGBoost achieve speed?
XGBoost uses **approximate greedy algorithm** with histogram-based binning. Features are binned into `max_bin` bins (default 256). Split candidates only at bin boundaries. Complexity reduces from O(n log n) to O(n · B) where B << n. Additionally, parallelization across features, cache-aware access, and sparsity-aware handling accelerate training. GPU version uses parallel histogram construction.

### 14. What is the difference between exact greedy and approximate greedy?
Exact greedy evaluates every possible split threshold by sorting all data points → O(n log n) expensive. Approximate greedy (histogram) bins data into quantiles (e.g., 256 bins), evaluates only bin boundaries → O(n) with small constant. Approximate is faster and often nearly as accurate; exact may be used for very small datasets (`tree_method='exact'`).

### 15. How does column subsampling (colsample_bytree) help?
`colsample_bytree` randomly selects a fraction of features for each tree, increasing ensemble diversity and reducing correlation between trees. Similar to Random Forest's feature randomness but applied in boosting framework. Helps prevent overfitting, especially with many redundant features.

### 16. What is the effect of subsample (row sampling)?
`subsample` trains each tree on a random subset of rows (stochastic gradient boosting). Prevents overfitting by introducing variance among trees. Typical value 0.8. Combined with `colsample_bytree` provides strong regularization. Note: Without subsample, boosting can overfit quickly on noisy datasets.

### 17. How would you tune XGBoost for a dataset with 5% positive class (binary)?
1. Set `scale_pos_weight = (95/5) = 19`.
2. Use AUC or F1-score as validation metric.
3. Tune `max_depth` (shallower to prevent overfitting minority class), `min_child_weight` (higher to ensure sufficient positives in leaf).
4. Consider `subsample` and `colsample_bytree` for robustness.
5. After training, tune classification threshold on validation (default 0.5 often suboptimal).

### 18. What are the three types of feature importance in XGBoost and when to use each?
1. **Gain**: Reduction in loss. Use for identifying predictive features.
2. **Cover**: Number of samples affected. Use to see how broadly a feature influences decisions.
3. **Weight**: Count of times feature used in splits. Use for debugging tree structure; can be misleading.
Prefer Gain for feature selection; SHAP values for detailed attribution.

### 19. How does SHAP integration work in XGBoost? Why is it exact?
XGBoost implements **TreeSHAP** algorithm that computes exact Shapley values for tree ensembles in O(TLD) time (T = trees, L = leaves, D = depth), exponential speedup over naive O(2^D). Exact because tree structure enables dynamic programming over paths. SHAP values are additive and consistent. Enables both global and local interpretability.

### 20. What is the difference between binary:logistic and binary:logitraw objective?
- `binary:logistic`: Outputs probability via sigmoid: `p = 1/(1+exp(-ŷ))`. Used for probability predictions.
- `binary:logitraw`: Outputs raw score ŷ (no sigmoid). Used if you want to apply custom threshold or when computing custom metrics that operate on raw margins. Most users use logistic.

---

## SECTION C: Staff Level (Questions 21–30)

### 21. Explain the mathematics behind optimal leaf value computation from gradient and hessian.
At each leaf, consider the second-order Taylor expansion of loss: `L ≈ L + g·w + ½ h·w²`, where g = Σ gradient, h = Σ hessian over samples in leaf. Adding regularization `λ·½w²` yields total: `Obj_leaf ≈ constant + g·w + ½(h+λ)·w²`. Derivative w.r.t w: `g + (h+λ)·w = 0` → optimal `w* = -g/(h+λ)`. If λ=0, w* = -g/h (negative gradient/hessian average). This closed form enables efficient loss reduction calculation.

### 22. How does XGBoost implement parallel learning? What are the limitations?
XGBoost parallelizes at **tree level** (building multiple trees concurrently in certain configurations) but typical boosting is sequential (tree k depends on tree k-1). Parallelism exists within a tree: **feature parallelism** splits columns across threads; **data parallelism** splits rows into blocks, each thread builds local histogram, then aggregates. **Block-wise** algorithm minimizes memory bandwidth. Limits: cannot parallelize gradient computation across trees due to sequential dependency. GPU further parallelizes histogram construction across thousands of cores.

### 23. When would you set gamma > 0? What does it control?
Gamma (γ) is the **minimum loss reduction** required to make a further split. If the gain from a candidate split is less than γ, the split is **pruned**. Setting γ > 0 acts as a regularization parameter that prevents splits with small improvements, reducing tree complexity and overfitting. Typical tuning: 0–5. High gamma → shallower trees. Useful when you suspect many weak splits are noise.

### 24. Describe how XGBoost handles categorical features. Why is it not as good as CatBoost?
XGBoost has **no native** categorical handling. Requires one-hot, target, or frequency encoding. CatBoost uses **ordered boosting** and **target-based ordering** to handle categorical variables without leakage and with efficient split finding. CatBoost's method respects categorical nature and avoids target encoding bias. XGBoost relies on user preprocessing, which can introduce leakage if done incorrectly.

### 25. Explain monotonic constraints and provide a business use case.
Monotonic constraints force the model to learn non-decreasing or non-increasing relationship between a feature and prediction. Example: real estate appraisal—house price must increase with square footage (monotone increasing). Set via `monotone_constraints` dict: `{'sqft': 1, 'age': -1}` (older houses less valuable). Implementation: during split evaluation, splits violating monotonicity are assigned -∞ gain. Use in financial lending (credit score positively correlated with approval) and pricing models.

### 26. What is quantile sketch and why is it important for approximate split finding?
Quantile sketch approximates the distribution of feature values using a summary data structure (e.g., `Column` object with quantiles). Instead of considering all `n` unique values, XGBoost considers candidate split points at quantile boundaries. With `max_bin=256`, only 255 candidates per feature. This reduces complexity from O(n) to O(B) per feature per node, enabling handling of massive datasets. Sketch accuracy increases with more rows; histograms store weighted counts enabling efficient gain calculation.

### 27. How does XGBoost's sparsity-aware split algorithm work?
When feature has missing values (np.nan), XGBoost stores only non-missing entries in a **compressed format** (e.g., `csr`). At split time, it iterates over non-missing values only; missing values are directed to whichever child yields higher gain (learned direction). This avoids O(missing_count) overhead. Algorithmic elegance: treat missing as a separate "branch" implicitly during gradient/hessian aggregation; no need to impute or create separate missing indicator column.

### 28. What is the relationship between base_score and the initial prediction?
`base_score` is the **global bias**—initial prediction before any trees (ŷ⁰). Usually set to `log(odds)` for logistic: if positive class prior is 50%, base_score=0 because `log(0.5/0.5)=0`. Imbalanced data: set to `log(positive/negative)`. Changing base_score shifts entire prediction curve; useful for strong class priors. Each tree then learns residuals from this starting point.

### 29. Describe a scenario where XGBoost would fail despite high AUC.
Scenario: Fraud detection with extreme class imbalance (0.01% fraud). Model achieves AUC=0.99 because it ranks fraud high. But at operational threshold (top 1% scored), only 20% of flagged are fraud (precision=0.2). High AUC masks poor precision. Also: If cost of false negative ≠ false positive, AUC not aligned with business cost. XGBoost optimizes ranking, not threshold-specific metric.

### 30. How would you implement a custom evaluation metric that doesn't match the objective?
Implement as Python function taking `(preds: np.ndarray, dtrain: DMatrix) → (str, float)` where return is metric name and value (lower=better for most). XGBoost will monitor but **not use it for gradient computation**. Example: F1-score at threshold 0.3:
```python
def f1_eval(preds, dtrain):
    labels = dtrain.get_label()
    preds_binary = (preds > 0.3).astype(int)
    f1 = f1_score(labels, preds_binary)
    return 'f1_0.3', -f1  # negative because XGBoost minimizes
```
For true integration into optimization, need custom gradient/hessian objective function.

---

## Additional Concept Review

### Core Mathematics Recap
- **Gradient** gᵢ = ∂L/∂ŷᵢ = residual (p - y for logistic)
- **Hessian** hᵢ = ∂²L/∂ŷᵢ² = p(1-p) for logistic
- **Leaf weight**: w* = -Σg / (Σh + λ)

### Debugging Checklist
1. [ ] Data types: No categorical strings (encode)
2. [ ] Missing: Use `np.nan`, not sentinel -999
3. [ ] Imbalance: Set `scale_pos_weight` if needed
4. [ ] Overfitting: Increase `gamma`, `lambda`, `max_depth` reduction
5. [ ] Underfitting: Increase `n_estimators`, reduce `lambda`
6. [ ] Calibration: Check reliability diagram; calibrate if needed
7. [ ] Threshold: Tune on validation, not default 0.5
8. [ ] CV: Use `GroupKFold` if grouped; `TimeSeriesSplit` if temporal

### Common Interview Pitfalls to Avoid
- Saying XGBoost handles categorical natively (it doesn't)
- Confusing gain vs weight importance
- Not knowing how leaf weights are computed (closed-form solution)
- Thinking `scale_pos_weight` changes class weights in loss (it scales gradient/hessian)
- Believing more trees always better (overfitting)
- Not mentioning sparsity or cache-aware optimizations when asked "why XGBoost fast"

### System Design Questions
- **How would you deploy XGBoost in real-time inference?** Export model to JSON/UBJSON; load in production service; use `predict()` method. Consider model size (pruning, `best_ntree_limit`), latency (GPU inference if available), feature preprocessing pipeline (same as training). Use ` booster.save_model()` for serialization.
- **How to update model with new data?** Retrain from scratch or use incremental learning? XGBoost **does not support** true incremental boosting (adding trees to existing model without full retraining). Retrain periodically with fresh data.
- **How to handle categorical variables in production?** Must apply same encoding as training (one-hot, target encoding). Store encoding mappings (category→index) in model artifact. For unknown categories at inference: treat as missing or "other" bucket.

---

*Files: METRICS.md | ASCII_DIAGRAMS.md | EDGE_CASES.md | INTERVIEW.md*