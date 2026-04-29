# Random Forest Regressor: Interview Questions (Junior-Staff)

## Bagging for Regression
1. What is bagging (bootstrap aggregating) and how does it apply to regression trees?
2. How does bagging reduce variance in regression without increasing bias?
3. Why do we use bootstrap samples (sampling with replacement) instead of just splitting the data?
4. What percentage of training data is typically left out (out-of-bag) for each tree in a Random Forest?
5. How does the independence of trees in bagging contribute to variance reduction?

## OOB Error Computation
6. How is the Out-of-Bag (OOB) error computed for a Random Forest Regressor?
7. Why is the OOB error considered an unbiased estimate of the test error?
8. Can OOB error be used for hyperparameter tuning? If so, give an example.
9. What are the limitations of OOB error (e.g., variance, small datasets)?
10. How does OOB error compare to cross-validation in terms of computational cost and bias?

## Why Random Forest Reduces Variance
11. Explain the bias-variance decomposition for Random Forest regression.
12. How does feature randomness (max_features) decrease the correlation between trees?
13. If trees were perfectly correlated, what would be the variance of the ensemble?
14. Why does averaging uncorrelated trees reduce variance more than averaging correlated ones?
15. What happens to the variance of the ensemble as the number of trees (n_estimators) increases?

## n_estimators Trade-off
16. What is the effect of increasing n_estimators on training time and prediction time?
17. After a certain point, why does increasing n_estimators not significantly improve performance?
18. How can you use OOB error to determine a sufficient n_estimators?
19. What are the risks of setting n_estimators too low?
20. Is there a downside to setting n_estimators very high (e.g., 1000) besides computation?

## max_features Effect on Diversity
21. What is the typical default value for max_features in Random Forest Regressor (in scikit-learn)?
22. How does decreasing max_features affect tree diversity and individual tree bias?
23. What happens if max_features is set to the total number of features?
24. How does max_features control the trade-off between tree strength and correlation?
25. Why might you set max_features to a lower value than the default in high-dimensional data?

## Feature Importance (Permutation vs. Gini)
26. How is Gini importance (or MSE decrease) computed for a feature in Random Forest Regression?
27. What is permutation importance and how is it different from Gini importance?
28. Why might permutation importance be preferred over Gini importance for feature selection?
29. Give an example of a feature that might have high Gini importance but low permutation importance.
30. How do you compute permutation importance for a regression task?

## Confidence Intervals via Quantiles
31. How can you obtain a prediction interval for a Random Forest Regressor using tree predictions?
32. What do the quantiles (e.g., 5th and 95th percentile) of tree predictions represent?
33. Are these prediction intervals calibrated to have exact frequentist coverage? Why or why not?
34. How does the width of the prediction interval relate to model uncertainty?
35. Can you use the same method to estimate conditional quantiles (e.g., median)? How?

## Comparison to Gradient Boosting
36. Compare the training procedure of Random Forest (bagging) and Gradient Boosting.
37. Which algorithm typically has higher bias: Random Forest or Gradient Boosting? Why?
38. Which algorithm is more prone to overfitting if not tuned properly?
39. How does the interpretation of feature importance differ between the two?
40. In what scenarios might you prefer Random Forest over Gradient Boosting for regression?

## Monotonic Constraints
41. Can Random Forest Regressor enforce monotonic constraints on features? Why or why not?
42. What tree-based methods can enforce monotonic constraints?
43. How would you check if a Random Forest model violates monotonicity expectations?

## Extrapolation Issue
44. Why can't Random Forest Regressor extrapolate beyond the range of the target variable in training data?
45. How does this limitation compare to linear regression or neural networks?
46. What are the practical implications of this limitation in real-world forecasting?

## When to Use RF vs. Single Tree or Linear
47. When would you prefer a single decision tree over a Random Forest?
48. When might linear regression outperform Random Forest Regression?
49. What characteristics of data make Random Forest a good choice?
50. How does the interpretability of Random Forest compare to a single tree and linear model?

## Bonus (Advanced Junior)
51. How does min_samples_leaf affect the bias-variance trade-off in Random Forest?
52. What is the effect of setting bootstrap=False on OOB error and tree correlation?
53. Can Random Forest be used for multiclass classification? How does it differ from regression?
54. What is the computational complexity of training a Random Forest Regressor?
55. How would you handle categorical features in a Random Forest Regressor (without one-hot encoding)?
56. What is the difference between Random Forest and Extremely Randomized Trees (ExtraTrees)?
57. How does Random Forest handle missing values (if the implementation supports it)?
58. Can you warm-start a Random Forest (add more trees to an existing forest)?
59. What is the role of random_state in ensuring reproducibility?
60. How does the performance of Random Forest change with the number of features (curse of dimensionality)?