# K-Nearest Neighbors (KNN) - Edge Cases

## Curse of Dimensionality: Distance Concentration

### The Problem
In high-dimensional spaces, the ratio of the farthest to nearest neighbor distance approaches 1.

```
D = 2:  max_distance / min_distance ≈ 2-5x
D = 10: max_distance / min_distance ≈ 1.5-2x
D = 100: max_distance / min_distance ≈ 1.01-1.1x
```

### Mathematical Intuition
For points uniformly distributed in unit hypercube [0,1]^D:

```
Expected nearest neighbor distance: (1/N)^(1/D)
Expected farthest neighbor distance: ≈ constant

As D → ∞: All distances converge to √(D/6) for uniform distribution
```

### Practical Impact
- k=5 neighbors may have nearly identical distances
- Ranking by distance becomes meaningless
- Classification reduces to random selection

### Mitigation
- Apply PCA to reduce dimensions before KNN
- Use feature selection to retain only relevant dimensions
- Consider domain-specific embedding methods

## Feature Scaling Criticality

### Unscaled Features Catastrophe
```
Sample point: [height=180cm, weight=75kg]
Training point 1: [height=179cm, weight=74kg]
Training point 2: [height=150cm, weight=75kg]

Euclidean distance to point 1: √((180-179)² + (75-74)²) = √2 ≈ 1.41
Euclidean distance to point 2: √((180-150)² + (75-75)²) = √900 = 30.0

Height dominates distance calculation (900 vs 1)!
```

### Correct Approach
```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### Edge Cases with Scaling
- **Zero variance features**: All values identical → division by zero in standardization
- **Outliers**: Standardization sensitive to mean/std; use RobustScaler
- **Category encoding**: One-hot encoded features have different scales (0,1) vs continuous

## Choice of k: Odd to Avoid Ties

### Tie Problem in Binary Classification
```
k = 4 neighbors: 2 vote Class A, 2 vote Class B → TIE
Resolution strategies (all problematic):
  - Random selection
  - Prefer majority class
  - Use weighted voting
```

### Solution: Use Odd k
```
k = 3 neighbors: Possible outcomes → 3-0, 2-1 (no tie possible)
k = 5 neighbors: Possible outcomes → 5-0, 4-1, 3-2 (no tie possible)
```

### Multi-class Ties
With C classes, use k not divisible by C:
- 3 classes: avoid k = 3, 6, 9, 12...
- General: k mod C ≠ 0

## Handling Imbalanced Data

### Problem
```
Dataset: 95% Class A, 5% Class B
k = 5: Most neighborhoods dominated by Class A
       Even if query is near Class B region, majority vote = A
```

### Solutions
1. **Weighted KNN**: Weight by inverse class frequency
   ```python
   weights = {class: 1/frequency for class in classes}
   ```

2. **Oversample minority or undersample majority** before KNN

3. **Adjust k**: Smaller k gives minority class more chance to influence

4. **Use probability thresholds**: Instead of 0.5, use class-specific thresholds

### Metric Selection for Imbalanced Data
- Avoid accuracy (misleading)
- Use: Precision, Recall, F1-score, ROC-AUC
- KNN with balanced class weights: `class_weight='balanced'`

## Computational Inefficiency

### Time Complexity
```
Training: O(1) - just store data
Prediction per query: O(N × D)
N = training samples, D = dimensions

100K samples, 100 dimensions: 10M operations per prediction!
```

### Brute Force Problem
```python
# Pseudocode for brute force
for each training_point in training_set:
    dist = compute_distance(query, training_point)  # O(D)
    store distance
sort distances  # O(N log N)
return top k neighbors  # O(k)
```

### When N is Large
- **KD-Tree**: O(D × log N) average, but degrades in high dimensions
- **Ball-Tree**: Better for high dimensions, O(D × log N)
- **Annoy, FAISS**: Approximate nearest neighbor libraries
- **Mini-batch**: Subsample training data for prediction

## Memory Storage of All Data

### Memory Requirement
```
Storage = N × D × 8 bytes (float64)
100K samples × 1000 dimensions × 8 = 800MB per model!

Plus: Must keep both features AND labels in memory
```

### RAM Constraints
- Large datasets may not fit in memory
- Each prediction accesses entire dataset
- No model compression possible (data IS the model)

### Workarounds
- **Data subsampling**: Keep representative subset
- **Dimensionality reduction**: Store PCA-transformed data
- **Distributed KNN**: Partition data across machines
- **Incremental KNN**: Process in batches (custom implementation)

## Empty Neighborhoods

### When Neighborhoods Are Empty
```
Scenario: New query point in region with no training data
- Sparse dataset, high dimensions
- Novel class not seen in training
- Out-of-distribution query

k=5 nearest neighbors found, but all have distance > threshold
```

### Handling Strategies
```python
# Set distance threshold
max_distance = 0.5  # domain-specific
neighbors = [n for n in candidates if distance(n) < max_distance]
if len(neighbors) == 0:
    return "Unknown" or default_class
```

### Edge Case: Identical Points
```
Query point exists in training set (distance = 0)
k=1: Returns exact match (nearest distance = 0)
k>1: Remaining neighbors may be far away
```

## Categorical Features

### Problem with Standard Distance
```
Feature: Color ∈ {Red, Green, Blue}
Encoded as: Red=1, Green=2, Blue=3

Distance(Green, Red) = |2-1| = 1
Distance(Green, Blue) = |2-3| = 1
But: Red and Blue "differ" by 2 in encoding!
```

### Solutions
1. **One-Hot Encoding**: Red=[1,0,0], Green=[0,1,0], Blue=[0,0,1]
   - Distance becomes √2 between any two colors (consistent)
   - Increases dimensionality

2. **Hamming Distance**: For categorical, count mismatches
   ```python
   def hamming_distance(x, y):
       return sum(xi != yi for xi, yi in zip(x, y))
   ```

3. **Mixed Features**: Use different metrics per feature type
   - Continuous: Euclidean/Manhattan
   - Categorical: Hamming
   - Combine: weighted sum of normalized distances

## Distance Metric Selection

### When to Use Each Metric

| Metric | Use Case | Avoid When |
|--------|----------|------------|
| Euclidean | Continuous features, similar scales, Gaussian-like clusters | High dimensions, outliers |
| Manhattan | Grid-like movement, outliers present, L1 prior | Circular clusters |
| Minkowski | Need flexibility in p parameter | Unsure of p value |
| Hamming | Categorical/binary features | Continuous features |
| Cosine | Text/direction important, magnitude irrelevant | Position matters |

### Domain-Specific Choices
- **Geographic data**: Haversine distance (great-circle)
- **Time series**: DTW (Dynamic Time Warping)
- **Text**: Cosine similarity on TF-IDF vectors
- **Images**: Perceptual hash distances

## KD-Tree Optimization

### How KD-Tree Works
```
Build tree by recursively splitting on median:

      [Split on x-axis at median]
           |
    Left(x < med)   Right(x >= med)
         |               |
    [Split on y]    [Split on y]
         |               |
    Continue...      Continue...

Search: Navigate tree, compute bounds, prune branches
```

### KD-Tree Limitations
- **High dimensions**: Degrades to O(N) (curse of dimensionality)
- **Rule of thumb**: KD-Tree efficient when D < 20
- **Worst case**: All points in leaf node → brute force anyway

### Ball-Tree Alternative
- Partitions data into hyperspheres (balls)
- Better for high dimensions than KD-Tree
- Still degrades in very high dimensions (D > 100)

## Additional Edge Cases

### 1. Missing Values
```
Neighbor has NaN in some feature:
- Skip that feature in distance (dimension-independent distance)
- Impute missing values before KNN
- Use only complete cases (loses data)
```

### 2. Duplicate Training Points
```
Duplicate points:
- Inflate importance of that region
- k=3 with 2 duplicates → effectively k=2 (one unique point counted twice)
- Solution: Remove duplicates before training
```

### 3. All Neighbors Same Class
```
k=5, all neighbors are Class A → High confidence (100%)
But: This may be due to class imbalance, not true confidence
```

### 4. Boundary Cases
```
Query exactly midway between two classes:
- k=odd ensures no tie in binary case
- Weighted KNN may still be 50-50 (use distance threshold)
```

### 5. Very Small k (k=1)
```
k=1: Sensitive to noise, overfits
- Single outlier can flip prediction
- No smoothing of decision boundary
- Useful for: catching anomalies, denoising
```
