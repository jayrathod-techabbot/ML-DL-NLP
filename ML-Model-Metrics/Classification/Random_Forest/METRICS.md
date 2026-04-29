# METRICS.md

## Ensemble Metrics
- **Bagging**: Reduces variance by averaging predictions from trees trained on bootstrap samples. Variance reduction proportional to correlation between trees: Var(ensemble) = ρσ² + (1-ρ)σ²/T, where ρ is average correlation, σ² variance of single tree, T number of trees.
- **OOB Error**: Internal validation using ~36.8% of samples not in bootstrap sample for each tree. Unbiased estimate of generalization error: OOB error = (1/N) ∑ᵢ L(yᵢ, ŷᵢ_OOB), where ŷᵢ_OOB is majority vote from trees where sample i was OOB.

## Individual Tree vs. Forest Metrics
- **Single Tree**: High variance, low bias; prone to overfitting.
- **Forest**: Variance reduced by factor (1-ρ)/T + ρ; bias similar to single tree. Expected prediction error: E[(y - ŷ_ensemble)²] = Bias² + Var(ensemble) + irreducible error.

## Feature Importance
- **Gini Importance**: Mean decrease in impurity averaged over trees. For feature j: Importance_j = (1/T) ∑ₜ₌₁ᵀ ∑ₜ₌₁ᵀ [Δi(sₜ, t)], where Δi is impurity decrease at split t in tree t.
- **Permutation Importance**: Increase in prediction error after permuting feature values. More reliable for correlated features; computed on OOB samples to avoid overfitting bias.

## ROC-AUC with Many Trees
- AUC stabilizes as T increases due to law of large numbers. For balanced classes, AUC ≈ Φ(√(T) * δ / √(2(1+ρ))), where δ is single-tree discriminatory power, ρ inter-tree correlation.
- Forest ROC curve smoother than single tree; variance of AUC estimate decreases as O(1/T).

## Calibration Issues
- RF probabilities often biased toward extremes (0/1) due to voting mechanism. Calibration error: E[|P(Y=1|X) - ŷ|] > 0.
- Correct via Platt scaling (logistic regression on OOB scores) or isotonic regression. Reliability diagrams show deviation from diagonal.

## Class Imbalance Handling via Balanced Random Forest
- **Balanced RF**: Under-sample majority class to match minority class size in each bootstrap sample. Reduces bias toward majority class.
- **Class Weighting**: Weight samples by inverse class frequency during impurity calculation: weight_k = N / (K * n_k), where n_k samples in class k.
- **Threshold Adjustment**: Optimize decision threshold on OOB samples for F1-score or cost-sensitive metrics.

## Computational Complexity
- **Training**: O(T * m * n log n) where m = max_features, n = samples. Each tree built on bootstrap sample (size n) with O(m n log n) splits.
- **Prediction**: O(T * log n) per sample (tree depth ~ log n for balanced splits).
- **Memory**: O(T * n) for storing trees; OOB storage adds O(n) for predictions.