# K-Means Clustering Interview Questions (Junior to Staff)

## Junior Level
1. What is the objective function of K-means clustering?
2. Explain the elbow method for choosing the number of clusters (k).
3. What is the silhouette coefficient and how is it interpreted?
4. Describe how k-means++ initialization works and why it is better than random initialization.
5. What are the steps of Lloyd's algorithm for K-means?
6. Define inertia (within-cluster sum of squares) in the context of K-means.
7. Why is K-means limited to Euclidean distance? What happens if we use another distance metric?
8. How does K-means handle empty clusters during iterations?
9. What is the convergence guarantee of Lloyd's algorithm?
10. What is the main problem with random initialization in K-means?

## Mid-Level
11. What is the computational complexity of K-means in terms of n (samples), k (clusters), d (dimensions), and i (iterations)?
12. When does K-means fail to produce good clusters? Give examples of data shapes where it struggles.
13. Why is feature scaling important before applying K-means?
14. How would you choose the optimal k if the elbow method is ambiguous? Mention at least two alternative methods.
15. Explain the relationship between inertia and silhouette score. Can they disagree?
16. What is the curse of dimensionality and how does it affect K-means?
17. How do outliers impact K-means clustering and what can be done to mitigate their effect?
18. Describe the difference between K-means and K-medoids (PAM). When would you prefer K-medoids?
19. What is the gap statistic and how is it used to estimate the number of clusters?
20. How does cluster size imbalance affect K-means and what are possible solutions?

## Senior / Staff Level
21. Prove or sketch a proof that Lloyd's algorithm converges to a local optimum in finite steps.
22. Discuss the NP-hardness of the K-means problem. What does this imply about finding the global optimum?
23. What is Hartigan's method for K-means and how does it differ from Lloyd's algorithm?
24. Explain BIRCH clustering and its advantages for large datasets compared to K-means.
25. What is spherical K-means and when is it used?
26. Derive the update rule for the centroid in K-means from the objective function.
27. How does the choice of distance metric relate to the Bregman divergence framework in generalized K-means?
28. Compare and contrast K-means with Gaussian Mixture Models (GMM) in terms of assumptions and flexibility.
29. What is the consensus clustering approach and how can it be used to improve the stability of K-means?
30. Discuss the limitations of using inertia, silhouette, Davies-Bouldin, and Calinski-Harabasz indices for validating clusters. When might these metrics be misleading?

---
*Last updated: 2026-04-24*