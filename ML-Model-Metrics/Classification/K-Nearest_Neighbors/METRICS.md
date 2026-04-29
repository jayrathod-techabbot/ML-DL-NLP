# K-Nearest Neighbors (KNN) - Metrics & Theory

## Instance-Based Learning

KNN is a **non-parametric, instance-based (lazy) learning algorithm** that does not learn an explicit mapping from features to targets during training. Instead, it stores all training instances and performs computation at prediction time.

- **Training Phase**: O(1) - merely stores the training data
- **Prediction Phase**: O(N × D) - computes distance to all N training samples with D dimensions
- **No explicit model**: The training set itself becomes the model

## Distance Metrics

### Euclidean Distance
Standard straight-line distance in Euclidean space.

```
d(x, y) = √(Σᵢ (xᵢ - yᵢ)²)
```

- Most commonly used metric
- Sensitive to scale differences between features
- Assumes features are comparable and normalized

### Manhattan Distance (L1 Norm)
Sum of absolute differences along each dimension.

```
d(x, y) = Σᵢ |xᵢ - yᵢ|
```

- More robust to outliers than Euclidean
- Appropriate for grid-like path calculations
- Less sensitive to large differences in individual features

### Minkowski Distance (Generalized)
Family of distance metrics parameterized by p.

```
d(x, y) = (Σᵢ |xᵢ - yᵢ|ᵖ)^(1/p)
```

- p = 1: Manhattan distance
- p = 2: Euclidean distance
- p → ∞: Chebyshev distance (max coordinate difference)

### Hamming Distance
For categorical features - counts positions where values differ.

```
d(x, y) = Σᵢ [xᵢ ≠ yᵢ]
```

- Used for string or categorical data
- Each mismatch contributes 1 to distance
- Ignores magnitude, only considers equality

## K Selection and Bias-Variance Trade-off

### Impact of k on Model Complexity

| k Value | Bias | Variance | Model Behavior |
|---------|------|----------|----------------|
| k = 1 | Low | High | Overfits, captures noise |
| Small k | Low-Medium | High-Medium | Complex, flexible boundaries |
| Optimal k | Balanced | Balanced | Best generalization |
| Large k | High | Low | Smooth, may underfit |
| k = N | Very High | Very Low | Always predicts majority class |

### Mathematical Intuition
- **Small k**: Model captures local patterns, sensitive to noise (high variance)
- **Large k**: Model averages over larger regions, loses local structure (high bias)

### Odd k to Avoid Ties
Using odd values of k in binary classification prevents ties in voting:
- k=3: Possible votes 3-0, 2-1 (no tie)
- k=4: Possible votes 2-2 (tie requires tie-breaking rule)

## Weighted Voting

Instead of equal voting, assign weights inversely proportional to distance.

```
weightᵢ = 1 / d(x, neighborᵢ)
prediction = argmax_c Σᵢ∈neighbors_of_c weightᵢ
```

Or using Gaussian kernel:
```
weightᵢ = exp(-d²(x, neighborᵢ) / (2σ²))
```

**Benefits**:
- Closer neighbors have stronger influence
- Reduces impact of distant neighbors in the k-set
- Improves performance when classes have varying density

## Scale Sensitivity and Standardization

Distance-based algorithms are **highly sensitive to feature scales**.

### Problem Illustration
```
Feature A: Range [0, 1000]
Feature B: Range [0, 1]

Distance dominated by Feature A regardless of Feature B's relevance
```

### Required Preprocessing
- **Standardization (Z-score)**: (x - μ) / σ → mean=0, std=1
- **Min-Max Scaling**: (x - min) / (max - min) → range [0, 1]
- **Robust Scaling**: Using median and IQR for outlier resistance

### Rule
Always standardize features before applying KNN, regardless of apparent similarity in scales.

## Curse of Dimensionality

As dimensionality D increases, the distance between points becomes increasingly similar.

### Distance Concentration
In high dimensions, the ratio of nearest to farthest neighbor distance approaches 1:

```
lim(D→∞) max(d) / min(d) → 1
```

This means all points become approximately equidistant, making the notion of "nearest" meaningless.

### Effects on KNN
- **Sparsity**: Data becomes sparse in high-dimensional space
- **Distance degradation**: Distance metrics lose discriminative power
- **Computational burden**: More dimensions = more computation per distance

### Mitigation Strategies
- **Dimensionality reduction**: PCA, t-SNE, autoencoders
- **Feature selection**: Remove irrelevant dimensions
- **Domain-specific features**: Craft meaningful low-dimensional representations

## ROC-AUC with Probability Estimates

KNN naturally provides probability estimates based on neighbor composition.

### Probability Estimation
For binary classification, probability of positive class:

```
P(y=1 | x) = (number of positive neighbors) / k
```

For multi-class:
```
P(y=c | x) = (number of neighbors with class c) / k
```

### ROC Curve Construction
1. Vary the decision threshold on probability estimates
2. Compute TPR and FPR at each threshold
3. Plot ROC curve and calculate AUC

### Advantages
- Probabilities are interpretable (fraction of neighbors)
- Smooth probability estimates with larger k
- Natural uncertainty quantification via neighbor diversity

## Cross-Validation for K Selection

### Procedure
1. Define range of k values to test (e．g., 1 to 30)
2. For each k, perform K-fold cross-validation
3. Compute average validation error
4. Select k with lowest error

### Implementation Considerations
```python
for k in k_range:
    model = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(model, X_train, y_train, cv=5)
    mean_scores.append(scores.mean())
```

### Best Practices
- Use **odd k values** to avoid ties in binary classification
- Consider **k √N** as upper bound (N = training samples)
- Use **stratified k-fold** for imbalanced datasets
- Validate that optimal k is stable across multiple CV splits

### Typical k Range
- Start with odd values: 1, 3, 5, 7, 9, 11, ...
- Upper limit often: √N or log₂(N)
- For small datasets: k ∈ [1, 20]
- For large datasets: k ∈ [5, 100]

## Computational Complexity Summary

| Operation | Time Complexity | Space Complexity |
|-----------|----------------|------------------|
| Training | O(1) | O(N × D) |
| Prediction (brute) | O(N × D) | O(1) |
| Prediction (KD-tree) | O(D × log N) | O(N × D) |
| Prediction (Ball-tree) | O(D × log N) | O(N × D) |

Where N = number of training samples, D = number of dimensions.
