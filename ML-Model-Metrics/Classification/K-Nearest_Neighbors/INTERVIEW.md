# K-Nearest Neighbors (KNN) - Interview Questions

## Junior Level (Questions 1-10)

### Q1. What is K-Nearest Neighbors and how does it work?
**Answer**: KNN is a non-parametric, instance-based (lazy) learning algorithm. For classification, it finds the k closest training samples to a query point and assigns the class that appears most frequently among those neighbors. There is no explicit training phase—the model simply stores all training data.

### Q2. Why is KNN called "lazy learning"?
**Answer**: KNN is called lazy learning because it does not learn a model during training. The training phase only stores the data (O(1) time), and all computation happens at prediction time when distances to all training points are calculated.

### Q3. What is the difference between k=1 and larger values of k?
**Answer**: k=1 creates highly complex, overfitted decision boundaries that capture noise. Larger k smooths the decision boundary by averaging over more neighbors, reducing variance but potentially increasing bias. Small k = low bias, high variance; large k = high bias, low variance.

### Q4. Why do we need to standardize features before using KNN?
**Answer**: KNN uses distance metrics, and features with larger scales dominate the distance calculation. For example, if one feature ranges from 0-1000 and another from 0-1, the first feature will dominate regardless of relevance. Standardization (z-score) makes all features contribute equally.

### Q5. What distance metrics can be used with KNN?
**Answer**: Common metrics include Euclidean (L2), Manhattan (L1), Minkowski (generalized), and Hamming (for categorical). Euclidean is most common for continuous features, Manhattan is more robust to outliers, and Hamming is used for categorical data.

### Q6. How do you choose the value of k?
**Answer**: Use cross-validation to test different k values (typically odd numbers like 1, 3, 5, 7...). Plot validation error vs k and choose the k with lowest error. Common upper bound is √N where N is the number of training samples.

### Q7. What is the time complexity of KNN for training and prediction?
**Answer**: Training is O(1) since it only stores data. Prediction is O(N × D) for brute-force where N is number of training samples and D is dimensions. With KD-tree/Ball-tree optimizations, prediction can be O(D × log N) in low dimensions.

### Q8. What is weighted KNN?
**Answer**: In weighted KNN, neighbors contribute votes proportional to their inverse distance (closer neighbors have more influence). Formula: weight = 1/distance or using a Gaussian kernel. This reduces the impact of distant neighbors within the k-set.

### Q9. Why do we often use odd values for k in binary classification?
**Answer**: Odd k values prevent ties in binary classification. With k=4, a 2-2 tie can occur requiring a tie-breaking rule. With k=3, possible outcomes are 3-0 or 2-1, avoiding ties entirely.

### Q10. What are the main advantages and disadvantages of KNN?
**Answer**:
- **Advantages**: Simple, no training phase, works for multi-class, non-linear boundaries, easy to understand
- **Disadvantages**: Computationally expensive at prediction, sensitive to scale, curse of dimensionality, requires large memory, sensitive to irrelevant features

---

## Mid Level (Questions 11-20)

### Q11. Explain the curse of dimensionality and its effect on KNN.
**Answer**: As dimensions increase, all points become approximately equidistant (distance concentration). The ratio of farthest to nearest neighbor distance approaches 1. This makes "nearest" meaningless since all points are similarly far. Also, data becomes sparse in high-dimensional space, requiring exponentially more samples.

### Q12. How does KNN handle imbalanced datasets?
**Answer**: Standard KNN favors majority class since neighborhoods are dominated by it. Solutions include: weighted KNN (by inverse class frequency), adjusting class weights, using stratified sampling, or applying SMOTE before KNN. Also use metrics like F1-score, ROC-AUC instead of accuracy.

### Q13. What is the difference between Euclidean and Manhattan distance, and when would you use each?
**Answer**: Euclidean is straight-line distance (√(Σ(x_i-y_i)²)), sensitive to outliers. Manhattan is sum of absolute differences (Σ|x_i-y_i|), more robust to outliers. Use Euclidean for spherical clusters and when all features are equally important. Use Manhattan for grid-like paths, high outlier presence, or L1-prior problems.

### Q14. Explain how KD-trees optimize KNN search.
**Answer**: KD-trees partition the feature space by recursively splitting on median values of dimensions. At prediction, the tree is traversed to find candidate neighborhoods, and branches are pruned using distance bounds. This reduces average complexity from O(N×D) to O(D×log N), but degrades in high dimensions (>20D).

### Q15. How does KNN provide probability estimates for ROC-AUC?
**Answer**: KNN estimates probability as the fraction of neighbors belonging to each class: P(y=c|x) = (number of neighbors with class c) / k. For ROC-AUC, vary the decision threshold on these probability estimates, compute TPR and FPR at each threshold, then calculate the area under the curve.

### Q16. Compare KNN with Naive Bayes. When would you use each?
**Answer**:
- **KNN**: Instance-based, non-linear boundaries, no assumptions about data distribution, computationally expensive at prediction, needs feature scaling
- **Naive Bayes**: Probabilistic, assumes feature independence, fast training and prediction, works well with high dimensions and text data
- **Use KNN when**: Non-linear decision boundaries, sufficient compute, moderate dimensions, local patterns matter
- **Use Naive Bayes when**: High dimensions, text classification, need fast prediction, features approximately independent

### Q17. What happens when the query point has no nearby neighbors (empty neighborhood)?
**Answer**: This occurs in sparse/high-dimensional spaces or out-of-distribution queries. Solutions include: setting a maximum distance threshold and returning "unknown" if all distances exceed it, using a default class, or falling back to a simpler model. This is common in high-dimensional sparse data.

### Q18. How do you handle categorical features in KNN?
**Answer**: Three main approaches: (1) One-hot encoding—converts to binary vectors, then use Euclidean/Manhattan distance; (2) Hamming distance—counts mismatches between categorical values; (3) Ordinal encoding with careful metric selection. One-hot increases dimensionality but preserves distance meaning.

### Q19. What is the Minkowski distance and how does it generalize other metrics?
**Answer**: Minkowski distance = (Σ|x_i-y_i|^p)^(1/p). When p=1, it's Manhattan; p=2, it's Euclidean; p→∞, it's Chebyshev (max coordinate difference). The parameter p controls the distance sensitivity—lower p is more robust to outliers, higher p emphasizes large differences.

### Q20. Explain the bias-variance trade-off in KNN with respect to k.
**Answer**: Small k (e.g., 1) has low bias (fits data closely) but high variance (sensitive to noise). Large k has high bias (oversmooths, may miss patterns) but low variance (stable predictions). The optimal k balances both, typically found via cross-validation.

---

## Senior Level (Questions 21-25)

### Q21. How would you optimize KNN for a dataset with 1 million samples and 1000 dimensions?
**Answer**: 
1. **Dimensionality reduction**: Apply PCA to reduce to ~50-100 dimensions before KNN
2. **Approximate Nearest Neighbors**: Use FAISS, Annoy, or HNSW for fast approximate search
3. **Feature selection**: Remove irrelevant features
4. **Data subsampling**: Keep only representative samples (e.g., via prototype selection)
5. **Distributed approach**: Partition data across machines
6. **Ball-tree over KD-tree**: Ball-tree handles higher dimensions better

### Q22. Explain the mathematical intuition behind distance concentration in high dimensions.
**Answer**: For points in D-dimensional unit hypercube, the expected squared distance between two random points is D/6 (for uniform distribution). As D increases, both nearest and farthest neighbor distances converge to √(D/6). The ratio max_distance/min_distance → 1, meaning all points become nearly equidistant. This is proven by the law of large numbers—each dimension contributes independently to the distance.

### Q23. Design a KNN system for real-time prediction with 10ms latency requirement on 100K samples.
**Answer**:
1. **Pre-index with FAISS or HNSW**: O(log N) or sub-linear search time
2. **Reduce dimensions**: PCA to ~20-50 dimensions
3. **Use approximate search**: Trade slight accuracy for speed (ANN libraries)
4. **Cache frequent queries**: Memoization for repeated queries
5. **Quantize features**: Lower precision (float32 instead of float64)
6. **Parallel search**: Use SIMD or GPU acceleration if available
7. **Precompute neighbor indices**: For common query regions

### Q24. How does weighted KNN affect the bias-variance trade-off compared to uniform KNN?
**Answer**: Weighted KNN with distance-based weights effectively creates an adaptive neighborhood where closer points dominate. This can reduce bias (better fit to local structure) but may increase variance if weights are too aggressive (extreme inverse distance). However, weighted KNN is often more robust to the choice of k since distant neighbors in the k-set have minimal influence. The optimal k may be larger with weighted KNN.

### Q25. Compare Ball-tree and KD-tree: algorithms, trade-offs, and when to use each.
**Answer**:
- **KD-tree**: Partitions space with axis-aligned hyperplanes at medians. Build O(N log N), search O(D log N) average. Degrades when D > 20.
- **Ball-tree**: Partitions data into hyperspheres (balls) with centroids and radii. Better for high dimensions since it uses data distribution rather than axis-aligned cuts.
- **Use KD-tree when**: Low dimensions (<20), axis-aligned structure, uniform data distribution
- **Use Ball-tree when**: Medium dimensions (20-100), non-uniform distributions, data has curved decision boundaries
- **Both degrade** in very high dimensions due to curse of dimensionality.

---

## Staff Level (Questions 26-30)

### Q26. How would you build a production KNN system that handles concept drift and scales to billions of samples?
**Answer**:
1. **Approximate Nearest Neighbors at scale**: Use hierarchical ANN (HNSW, FAISS with IVF+PQ) for billion-scale search
2. **Handle concept drift**: 
   - Sliding window of recent samples with TTL (time-to-live)
   - Periodically retrain index with fresh data
   - Ensemble with decay-weighted neighborhoods (temporal weighting)
3. **Distributed architecture**:
   - Shard data across nodes by clustering (product quantization)
   - Query routing to relevant shards
   - Merge results from multiple shards
4. **Online updates**: Incremental index updates (add/remove points) without full rebuild
5. **Monitoring**: Track neighborhood composition changes, prediction confidence degradation
6. **Hybrid approach**: Use KNN for local regions, global model for regions with sparse data

### Q27. Mathematically derive why the optimal k often scales with √N (N = training samples).
**Answer**: From statistical learning theory, the bias-variance decomposition for KNN shows:
- Bias term: O(1/k) for smooth decision boundaries
- Variance term: O(k/N) due to sampling variance of k neighbors from N samples

Total error ≈ Bias² + Variance = O(1/k²) + O(k/N)

To minimize: differentiate w.r.t k:
d/dk [1/k² + k/N] = -2/k³ + 1/N = 0
→ k³ ∝ N → k ∝ N^(1/3)

However, practical considerations (finite sample effects, boundary bias) often lead to k ∝ √N as a heuristic upper bound. The exact optimal k depends on the true decision boundary smoothness and noise level.

### Q28. Critically analyze KNN's sample complexity compared to parametric models.
**Answer**:
- **KNN sample complexity**: O(N^(D/(D+2))) for D dimensions (very poor in high D)
- **Parametric models** (e.g., logistic regression): O(D) samples suffice regardless of N

In low dimensions, KNN can achieve optimal rates with enough samples. In high dimensions, KNN needs exponentially more samples (curse of dimensionality). However, KNN is **agnostic to model misspecification**—it converges to Bayes optimal with infinite samples, while parametric models are biased if the model class is wrong. The trade-off: KNN needs more data but is more flexible; parametric models need less data but assume correct specification.

### Q29. Design a KNN variant that handles mixed data types (numerical, categorical, text, temporal) with missing values.
**Answer**:
```
Heterogeneous KNN Architecture:

1. Feature Grouping:
   - Numerical: Standardize, use Euclidean/Manhattan
   - Categorical: One-hot encode or use Hamming
   - Text: TF-IDF + Cosine similarity
   - Temporal: DTW for sequences or extract features (trend, seasonality)

2. Combined Distance Metric:
   d(x,y) = Σᵢ wᵢ × dᵢ(xᵢ, yᵢ) / Z
   where dᵢ is the appropriate metric per feature type, wᵢ are learned weights

3. Missing Value Handling:
   - Option A: Compute distance only over observed features, normalize by count
   - Option B: Impute with feature-specific methods (mean for num, mode for cat)
   - Option C: Use embedding-based representations that handle missing natively

4. Weight Learning:
   - Learn feature weights via cross-validation or mutual information
   - Attention mechanism: query-dependent feature importance
```

### Q30. How would you theoretically and empirically diagnose if KNN is the right model for a given problem?
**Answer**:
**Theoretical Diagnostics**:
1. **Dimensionality check**: If D > 50 and no dimensionality reduction possible, KNN likely poor
2. **Data distribution**: KNN works well when decision boundaries are locally smooth and data is dense
3. **Sample size**: Need sufficient samples for desired k (rule of thumb: N > 10×k×C for C classes)
4. **Feature relevance**: Irrelevant features hurt KNN severely (equal weight in distance)

**Empirical Diagnostics**:
1. **k-NN regression baseline**: Compare 1-NN error to Bayes error estimate
2. **Distance distribution analysis**: Plot distances to k-th neighbor; if variance low, KNN viable
3. **Cross-validation curve**: If optimal k is very large (close to N), model is underfitting
4. **Dimensionality probe**: Run KNN after PCA with varying components; if performance drops sharply after few components, original space too sparse
5. **Neighbor homogeneity**: Check if k neighbors tend to share the same label (high = KNN suitable)
6. **Compare to linear baseline**: If linear model performs similarly, KNN's non-linearity isn't needed
7. **Computational budget**: If prediction latency or training size prohibits KNN, consider alternatives
