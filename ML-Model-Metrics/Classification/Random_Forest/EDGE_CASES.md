# EDGE_CASES.md

## Overfitting Still Possible with Too Many Trees
- While Random Forest reduces variance, increasing trees does not increase overfitting in theory (due to averaging). However, individual trees can overfit if too deep, and the ensemble may overfit noise if trees are correlated and deep.
- Solution: Limit tree depth (max_depth) or increase min_samples_leaf.

## Feature Importance Bias
- Gini importance favors high-cardinality features (more split points) and continuous features over categorical.
- Permutation importance can be biased when features are correlated (importance shared among correlated features).
- Solution: Use conditional permutation importance or SHAP values for unbiased importance.

## Correlation Between Trees Reduces Variance Reduction
- Variance of ensemble: Var = ρσ² + (1-ρ)σ²/T, where ρ is average correlation between trees.
- As ρ increases (e.g., due to small max_features or small dataset), variance reduction plateaus.
- Solution: Increase max_features to decorrelate trees, but note trade-off with bias.

## Hyperparameter Tuning (n_estimators, max_features)
- **n_estimators**: More trees reduce variance but diminish returns after a point (OOB error stabilizes). Typically 100-500 sufficient.
- **max_features**: Controls correlation and strength of trees. Lower -> more decorrelation, weaker trees; higher -> stronger trees, more correlation.
  - Common defaults: sqrt(p) for classification, p/3 for regression (p = number of features).
- Other key parameters: max_depth, min_samples_split, min_samples_leaf.

## Memory Usage with Many Deep Trees
- Each tree stores splits, thresholds, and leaf values. Memory per tree O(nodes) ~ O(2^depth) for full binary tree.
- Deep trees (no depth limit) can cause O(T * 2^depth) memory, infeasible for large depth.
- Solution: Limit max_depth or use min_samples_leaf to control tree size.

## OOB vs. Validation Set
- OOB error is unbiased but uses only ~63% of data per tree (bootstrap sample). May be noisy with small datasets.
- Validation set (hold-out) uses a fixed fraction, can be more stable if large enough but wastes training data.
- OOB is convenient for tuning without separate validation set; however, for final evaluation, use hold-out or cross-validation.

## Class Imbalance in RF
- Standard RF biased toward majority class due to impurity reduction (Gini/entropy) favoring majority class splits.
- Solutions:
  1. Balanced Random Forest: under-sample majority class in each bootstrap sample.
  2. Class weights: weight impurity reduction by inverse class frequency.
  3. Post-hoc threshold adjustment: optimize threshold on OOB or validation set for metric of interest (F1, AUC).
  4. Use stratified bootstrap sampling to maintain class ratios in each sample (though still biased without weighting).