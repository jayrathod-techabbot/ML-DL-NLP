# INTERVIEW.md

## Junior Level

**Q1: What is the main idea behind Random Forest?**
A: Random Forest is an ensemble learning method that constructs multiple decision trees during training and outputs the mode of the classes (classification) or mean prediction (regression) of the individual trees. It uses bagging (bootstrap aggregating) and feature randomness to create diverse trees and reduce overfitting.

**Q2: How does bagging work in Random Forest?**
A: Bagging involves creating multiple bootstrap samples (random samples with replacement) from the original dataset. Each tree is trained on a different bootstrap sample. The final prediction is obtained by averaging (regression) or voting (classification) across all trees.

**Q3: What is the purpose of using random subsets of features in Random Forest?**
A: Selecting a random subset of features at each split decorrelates the trees, ensuring that the ensemble benefits from variance reduction. If all features were considered, trees might be similar (especially if one feature is dominant), reducing the effectiveness of averaging.

**Q4: What is Out-of-Bag (OOB) error and how is it calculated?**
A: OOB error is an internal estimate of the generalization error. For each tree, about one-third of the samples are left out (not in the bootstrap sample) and serve as a test set for that tree. The OOB error is the average error of each sample predicted by the trees for which it was OOB.

**Q5: How does Random Forest handle missing values?**
A: Random Forest can handle missing values by using surrogate splits or by imputing missing values with the mean/mode of the feature. However, the basic implementation in scikit-learn does not support missing values; they must be imputed beforehand.

**Q6: What is the difference between Random Forest and a single decision tree?**
A: A single decision tree is prone to overfitting and high variance. Random Forest reduces variance by averaging multiple de-correlated trees, leading to better generalization and robustness.

**Q7: How do you interpret feature importance in Random Forest?**
A: Feature importance is typically measured by the average decrease in impurity (Gini or entropy) across all trees, weighted by the number of samples affected. Higher importance indicates the feature contributes more to the prediction accuracy.

**Q8: Can Random Forest be used for regression? If so, how?**
A: Yes, Random Forest can be used for regression. Instead of voting for classification, it averages the predictions of all trees for a given sample.

**Q9: What is the effect of increasing the number of trees (n_estimators) in Random Forest?**
A: Increasing the number of trees generally reduces variance and improves stability, but after a certain point, the improvement plateaus. It does not cause overfitting due to the averaging effect.

**Q10: What are the main hyperparameters in Random Forest?**
A: Key hyperparameters include n_estimators (number of trees), max_features (number of features to consider at each split), max_depth (maximum depth of the tree), min_samples_split (minimum samples to split a node), and min_samples_leaf (minimum samples in a leaf).

## Intermediate Level

**Q11: Explain the bias-variance trade-off in Random Forest.**
A: Random Forest reduces variance by averaging multiple trees, while the bias is similar to that of a single decision tree. The ensemble aims to lower variance without significantly increasing bias, thus improving prediction error.

**Q12: Why does Random Forest reduce overfitting compared to a single decision tree?**
A: Overfitting in a single tree arises from capturing noise. Random Forest introduces randomness via bootstrap sampling and feature selection, creating diverse trees that make different errors. Averaging cancels out these errors, reducing overfitting.

**Q13: What is the relationship between the correlation of trees and the variance of the ensemble?**
A: The variance of the ensemble is given by: Var = ρσ² + (1-ρ)σ²/T, where ρ is the average correlation between trees, σ² is the variance of a single tree, and T is the number of trees. Lower ρ leads to greater variance reduction.

**Q14: How does max_features affect the model?**
A: A lower max_features increases tree decorrelation (lower ρ) but may increase bias because each tree is weaker. A higher max_features makes trees stronger but more correlated, reducing the variance reduction benefit. There is a trade-off.

**Q15: What is the computational complexity of training a Random Forest?**
A: Training complexity is O(T * m * n log n), where T is the number of trees, m is the number of features considered at each split (max_features), and n is the number of samples. Each tree is built on a bootstrap sample of size n, and finding the best split at each node is O(m n log n) for sorting.

**Q16: How does Random Forest handle class imbalance?**
A: Standard Random Forest may be biased toward the majority class. Techniques to handle imbalance include: using class weights, balanced bootstrap sampling (Balanced Random Forest), or adjusting the decision threshold based on OOB or validation performance.

**Q17: What is the difference between Random Forest and Extra Trees (Extremely Randomized Trees)?**
A: Both are ensemble methods, but Extra Trees introduces more randomness: it uses the entire sample (not bootstrap) and selects random splits for features (rather than the best split). This leads to even lower variance but potentially higher bias.

**Q18: Can Random Forest capture non-linear relationships and interactions?**
A: Yes, decision trees can model non-linear relationships and interactions by partitioning the feature space. Random Forest, as an ensemble of trees, inherits this capability and often captures complex patterns better than a single tree.

**Q19: What is the purpose of min_samples_leaf and how does it affect the model?**
A: min_samples_leaf sets the minimum number of samples required to be in a leaf node. Increasing this value makes the tree more conservative (less prone to overfitting) by preventing leaves with very few samples, thus increasing bias but reducing variance.

**Q20: How would you validate a Random Forest model?**
A: Validation can be done using OOB error (convenient, no extra data needed), a hold-out validation set, or cross-validation. OOB is nearly unbiased and uses all data for training (each tree uses ~63% of data). For final evaluation, a separate test set is preferred.

## Senior Level

**Q21: Explain why Random Forest is not prone to overfitting as the number of trees increases.**
A: The law of large numbers ensures that the average of the tree predictions converges to the expected value. Since each tree is trained on a different bootstrap sample and uses random feature subsets, their errors are uncorrelated on average, and averaging reduces variance without increasing bias.

**Q22: How does Random Forest perform on high-dimensional data?**
A: Random Forest can handle high-dimensional data well because it selects subsets of features, reducing the curse of dimensionality. However, if many features are irrelevant, performance may degrade; feature selection beforehand can help.

**Q23: What are the limitations of Random Forest in extrapolation?**
A: Random Forest cannot extrapolate beyond the range of the training data because decision trees make predictions based on the mean/mode of leaf nodes, which are bounded by the training data. For regression, predictions for values outside the training range will be the average of the nearest training values.

**Q24: How does Random Forest compare to Gradient Boosting Machines (GBM) in terms of bias and variance?**
A: Random Forest reduces variance via bagging, while GBM reduces bias via sequential learning (boosting). Random Forest is generally less prone to overfitting than GBM but may have higher bias. GBM often achieves higher accuracy but requires more careful tuning.

**Q25: What is the effect of correlated features on Random Forest feature importance?**
A: Correlated features can lead to unstable and misleading importance scores. The importance may be shared arbitrarily among correlated features, making it difficult to identify the truly important feature. Conditional permutation importance or SHAP values can mitigate this.

**Q26: How would you tune a Random Forest model for a large dataset?**
A: Start with a reasonable number of trees (e.g., 100-200) and use OOB error to estimate performance. Tune max_features (try sqrt(p), p/3, etc.), then adjust tree depth via max_depth or min_samples_leaf. Use randomized search or Bayesian optimization for efficiency.

**Q27: Explain how Random Forest can be used for feature selection.**
A: Features with low importance (based on mean decrease in impurity or permutation importance) can be removed. Recursive feature elimination (RFE) with Random Forest can also be used to iteratively remove the least important features.

**Q28: What is the difference between Random Forest and AdaBoost?**
A: Random Forest uses bagging (parallel training) and random feature selection, reducing variance. AdaBoost uses boosting (sequential training) focusing on misclassified samples, reducing bias. Random Forest is more robust to noise and outliers.

**Q29: How does Random Forest handle categorical variables?**
A: Random Forest implementations (like scikit-learn) require categorical variables to be encoded numerically (e.g., one-hot or ordinal encoding). Some implementations (like R's randomForest) handle categorical variables natively by considering splits based on categories.

**Q30: What are the production considerations for deploying a Random Forest model?**
A: Consider model size (number of trees and depth), inference latency (linear in number of trees), memory footprint, and the need for feature preprocessing (imputation, encoding). Monitor for data drift and consider using OOB error for ongoing validation. Model compression techniques (like pruning) can reduce size if needed.