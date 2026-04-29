# Random Forest Regressor: Metrics and Evaluation

## Ensemble Averaging (Mean of Base Learners)
Random Forest Regressor predicts by taking the average (mean) of predictions from all individual decision trees in the ensemble.
- Each tree is trained on a bootstrap sample of the training data.
- Final prediction: \(\hat{y} = \frac{1}{B} \sum_{b=1}^{B} \hat{y}_b\), where \(B\) is the number of trees and \(\hat{y}_b\) is the prediction of tree \(b\).
- This averaging reduces variance without increasing bias, assuming trees are uncorrelated.

## OOB Error Estimate for Regression (MSE)
Out-of-Bag (OOB) error provides an internal validation metric:
- For each tree, about one-third of the samples are left out (not in the bootstrap sample).
- The OOB prediction for a sample is the average of predictions from all trees for which that sample was OOB.
- OOB MSE is computed as the mean squared error between the OOB predictions and the true values for all samples.
- OOB error is an unbiased estimate of the test error and can be used for model selection without a separate validation set.

## Reduction in Variance (Bias-Variance Decomposition)
The expected prediction error can be decomposed into bias², variance, and irreducible error.
- For a single decision tree: high variance, low bias (if deep enough).
- Random Forest reduces variance by averaging multiple de-correlated trees.
- Variance of the ensemble: \(\text{Var}(\hat{y}) = \rho \sigma^2 + \frac{1-\rho}{B} \sigma^2\), where \(\rho\) is the average correlation between trees, \(\sigma^2\) is the variance of a single tree, and \(B\) is the number of trees.
- As \(B\) increases, variance approaches \(\rho \sigma^2\). Thus, reducing tree correlation (via feature randomness) is key.
- Bias remains similar to that of a single tree (slightly increased due to randomness in feature selection).

## Feature Importance (MSE Decrease)
Feature importance measures how much each feature contributes to reducing impurity (MSE for regression).
- For each tree, the total decrease in MSE (impurity) attributed to a feature is summed over all splits where that feature is used.
- This decrease is averaged over all trees and normalized.
- Features that consistently lead to larger MSE reductions are deemed more important.
- Note: Importance can be biased towards features with more categories or continuous values; permutation importance is an alternative.

## R² via Ensemble Score
The coefficient of determination (R²) for the Random Forest Regressor is computed as:
- \(R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2}\)
- Where \(\hat{y}_i\) is the ensemble prediction (average of tree predictions) for sample \(i\).
- R² can be evaluated on training, OOB, or test data.
- OOB R² provides an internal estimate of generalization performance.

## Confidence Intervals via Quantiles of Tree Predictions
Individual tree predictions form a distribution for each sample.
- For a given sample, collect predictions from all trees: \(\{\hat{y}_1, \hat{y}_2, ..., \hat{y}_B\}\).
- Compute alpha and (1-alpha) quantiles (e.g., 5th and 95th percentiles) to form a prediction interval.
- This interval reflects model uncertainty due to finite training set and model randomness.
- Note: These intervals are not calibrated to have exact frequentist coverage but provide a useful heuristic.

## Bootstrap Aggregation Effect on Overfitting
Bootstrap aggregation (bagging) reduces overfitting:
- Each tree is trained on a different bootstrap sample, leading to diverse models.
- Averaging over these models smooths predictions and reduces variance.
- Overfitting is still possible if individual trees are too deep (low bias, high variance) and noise is high, but the ensemble is more robust than a single tree.
- As number of trees increases, overfitting due to model averaging decreases, but computational cost increases.

## Comparison to Single Tree
- Single Decision Tree:
  - Prone to high variance (overfitting) if not pruned.
  - Piecewise constant predictions.
  - Feature importance based on impurity reduction (single tree).
  - No internal error estimation (requires cross-validation).
- Random Forest Regressor:
  - Lower variance due to averaging and decorrelation.
  - More robust to noise and outliers.
  - Provides OOB error estimate and feature importance averages.
  - Slightly higher bias due to randomness in feature selection but often better overall performance.
  - Predictions are smoother (though still piecewise constant) due to averaging.