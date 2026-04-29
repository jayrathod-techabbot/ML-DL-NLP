# Quick Reference Index

**Total algorithms documented**: 20  
**Total files**: 87  
**Estimated reading time**: 30+ hours comprehensive

---

## By Algorithm Type

### Classification (7)
| Algorithm | Folder Path | Key Metrics | Interview Qs |
|-----------|------------|-------------|--------------|
| Logistic Regression | `Classification/Logistic_Regression/` | Accuracy, Precision, Recall, F1, ROC-AUC, Log Loss, MCC | 40 |
| Decision Tree | `Classification/Decision_Tree/` | Gini, Entropy, Feature Importance, AUC, F1 | 50 |
| Random Forest | `Classification/Random_Forest/` | OOB Error, Mean Decrease Impurity, AUC | 30 |
| SVM | `Classification/Support_Vector_Machine/` | Margin, Support Vectors, Hinge Loss, Platt Calibration | 30 |
| Naive Bayes | `Classification/Naive_Bayes/` | Log Probability, MAP, Laplace Smoothing | 38 |
| KNN | `Classification/K-Nearest_Neighbors/` | Distance Metrics, k-selection, Weighted Voting | 30 |
| XGBoost | `Classification/XGBoost/` | Gain, Log Loss, AUC, Feature Importance (gain) | 30 |

### Regression (6)
| Algorithm | Folder Path | Key Metrics | Interview Qs |
|-----------|------------|-------------|--------------|
| Linear Regression | `Regression/Linear_Regression/` | MSE, RMSE, MAE, R², Adjusted R², AIC/BIC | 30 |
| Ridge/Lasso | `Regression/Ridge_Lasso/` | L2/L1 Penalty, λ Tuning, Regularization Path | 30 |
| SVR | `Regression/Support_Vector_Regression/` | ε-Insensitive Loss, R², C/ε Parameters | 30 |
| Decision Tree Regressor | `Regression/Decision_Tree_Regressor/` | Variance Reduction, Piecewise Constant | 50 |
| Random Forest Regressor | `Regression/Random_Forest_Regressor/` | OOB MSE, Ensemble Averaging, Prediction Intervals | 30 |
| XGBoost Regressor | `Regression/XGBoost_Regressor/` | Gradient Boosting, RMSE, Quantile Loss, Gain | 30 |

### Clustering (4)
| Algorithm | Folder Path | Key Metrics | Interview Qs |
|-----------|------------|-------------|--------------|
| K-Means | `Clustering/K-Means/` | Inertia, Elbow, Silhouette, ARI | 30 |
| DBSCAN | `Clustering/DBSCAN/` | Density Reachability, DBCV, ε, min_samples | 30 |
| Hierarchical | `Clustering/Hierarchical_Clustering/` | Linkage (single/complete/average/Ward), Dendrogram, CPCC | 30 |
| Gaussian Mixture | `Clustering/Gaussian_Mixture_Models/` | Log-Likelihood, BIC/AIC, EM, Soft Assignments | 30 |

### Dimensionality Reduction (3)
| Algorithm | Folder Path | Key Metrics | Interview Qs |
|-----------|------------|-------------|--------------|
| PCA | `Dimensionality_Reduction/Principal_Component_Analysis/` | Explained Variance Ratio, Eigenvalues, Scree Plot | 30 |
| t-SNE | `Dimensionality_Reduction/t-SNE/` | KL Divergence, Perplexity, Trustworthiness, Continuity | 30 |
| UMAP | `Dimensionality_Reduction/UMAP/` | Cross-Entropy, n_neighbors, min_dist, Trustworthiness | 30 |

---

## Metric Cheat Sheets

### Classification Essentials
```
Binary metrics (per class):
  Accuracy = (TP+TN)/(TP+TN+FP+FN)
  Precision = TP/(TP+FP)    [PPV]
  Recall = TP/(TP+FN)       [TPR, Sensitivity]
  F1 = 2PR/(P+R)           [Harmonic mean]
  Specificity = TN/(TN+FP)  [TNR]
  ROC-AUC = P(score_pos > score_neg)  [0.5–1.0]
  PR-AUC = Area under P-R curve       [better for imbalance]
  Log Loss = -[y log p + (1-y) log(1-p)]  [probabilistic]
```

### Regression Essentials
```
Error metrics:
  MSE = Σ(y-ŷ)²/n      [squared penalty]
  RMSE = √MSE          [same units as y]
  MAE = Σ|y-ŷ|/n      [robust]
  R² = 1 - RSS/TSS    [variance explained]
  Adjusted R² = 1 - [(1-R²)(n-1)/(n-p-1)]  [penalized]
  MAPE = (100%/n)Σ|(y-ŷ)/y|  [percentage]
```

### Clustering Essentials
```
External (with labels):
  ARI = adjusted for chance  [-1,1]
  NMI = normalized MI       [0,1]
  FMI = √(Prec×Recall)      [0,1]

Internal (no labels):
  Silhouette = (b-a)/max(a,b)  [-1,1] higher better
  Calinski-Harabasz = BSS/(k-1) / WSS/(n-k)  ↑ better
  Davies-Bouldin = avg max((R_i+R_j)/d(c_i,c_j)) ↓ better
```

---

## Interview Preparation Guides

### Junior-Level Focus (0–2 years)
- **Classification**: What is logistic regression? Define accuracy/precision/recall. What is F1?
- **Regression**: What is MSE vs MAE? What does R² mean?
- **Clustering**: K-means objective, elbow method.
- **DR**: What is PCA? Why standardize?

### Mid-Level Focus (2–5 years)
- Derive logistic regression loss from MLE.
- Handle class imbalance (class weights, metrics).
- Regularization: Ridge vs Lasso.
- Kernel trick in SVM.
- EM algorithm for GMM.
- t-SNE perplexity effect.

### Senior-Level Focus (5+ years)
- Prove convexity of logistic loss.
- Design A/B test comparing models.
- Production monitoring strategies.
- Bias-variance in boosting vs. bagging.
- Cost-sensitive threshold selection.
- Scalability architectures (distributed training).

### Staff Engineer Focus (Architecture)
- System design for model serving (<10ms latency).
- Cross-team ML standardization.
- Model governance & ethics review.
- Multi-model ensemble strategies.
- Model drift detection & automated retraining.

---

## Common Interview Scenarios

| Scenario | Expected Metric | Why |
|----------|----------------|-----|
| Fraud detection (imbalanced) | Precision or PR-AUC | False alarms costly |
| Cancer screening | Recall | False negatives deadly |
| Spam filter | Precision | False positives = lost email |
| Pricing regression | RMSE | Large errors penalized |
| Customer segmentation | Silhouette | Cluster quality |
| Visualization | t-SNE/UMAP trustworthiness | Structure preservation |

---

## Quick Troubleshooting

**Problem**: "Accuracy 99% but model useless"
→ Check class balance → Use F1/MCC.

**Problem**: "High train, low test RMSE"
→ Overfitting → Increase regularization, reduce depth, early stopping.

**Problem**: "AUC 0.9 but precision 0.1 at threshold 0.5"
→ PR-AUC might be low → Choose threshold via F1 or cost function.

**Problem**: "Silhouette 0.3, but business says clusters good"
→ Silhouette assumes spherical; may penalize valid density shapes → Visualize.

**Problem**: "PCA variance 95% with 2 components, but visualization messy"
→ Variance ≠ structure → Use t-SNE/UMAP for visualization.

---

## Mathematical Notation Guide

```
Symbols used throughout:
  ŷ  – predicted value
  y  – true value
  ȳ – mean of y
  TP – true positives
  FP – false positives
  FN – false negatives
  TN – true negatives
  p  – predicted probability
  σ  – sigmoid function
  w  – feature weights/coefficients
  θ  – model parameters
  L  – loss function
  ℓ  – log-likelihood
  N  – number of samples
  d  – number of features
  k  – number of clusters/classes
```

---

## Contact & Contributions

This repository is maintained as a **living document**. For questions, suggestions, or contributions:
- Open an issue at repository.
- Submit pull request with improvements.
- Follow the 4-file structure per-algorithm.

**License**: Educational use – cite appropriately.

---

> **Pro tip**: Bookmark this index file for rapid navigation. Start with your algorithm's `METRICS.md`, then `EDGE_CASES.md` before production deployment. Use `INTERVIEW.md` 2 weeks before interview for spaced repetition learning.
