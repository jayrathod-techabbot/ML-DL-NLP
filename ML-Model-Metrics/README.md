# Machine Learning Model Metrics Repository

A comprehensive, structured repository of evaluation metrics for Machine Learning algorithms. This documentation serves as both a technical reference and interview preparation guide.

---

## Repository Structure

```
ML-Model-Metrics/
├── README.md                           # This file
├── Classification/
│   ├── README.md                      # Classification metrics overview
│   ├── Logistic_Regression/
│   ├── Decision_Tree/
│   ├── Random_Forest/
│   ├── Support_Vector_Machine/
│   ├── Naive_Bayes/
│   ├── K-Nearest_Neighbors/
│   ├── XGBoost/
│   └── LightGBM/
├── Regression/
│   ├── README.md                      # Regression metrics overview
│   ├── Linear_Regression/
│   ├── Ridge_Lasso/
│   ├── Support_Vector_Regression/
│   ├── Decision_Tree_Regressor/
│   └── Random_Forest_Regressor/
├── Clustering/
│   ├── README.md                      # Clustering metrics overview
│   ├── K-Means/
│   ├── DBSCAN/
│   ├── Hierarchical_Clustering/
│   └── Gaussian_Mixture_Models/
└── Dimensionality_Reduction/
    ├── README.md                      # Dimensionality reduction metrics
    └── Principal_Component_Analysis/
```

---

## Quick Reference Index

### Classification Metrics
- **Accuracy** – Overall correctness ratio
- **Precision** – Positive predictive value
- **Recall (Sensitivity)** – True positive rate
- **F1-Score** – Harmonic mean of precision & recall
- **ROC-AUC** – Area under the Receiver Operating Characteristic curve
- **PR-AUC** – Area under the Precision-Recall curve
- **Log Loss** – Logarithmic loss (cross-entropy)
- **MCC** – Matthews correlation coefficient

### Regression Metrics
- **MSE** – Mean Squared Error
- **RMSE** – Root Mean Squared Error
- **MAE** – Mean Absolute Error
- **R² (R-squared)** – Coefficient of determination
- **MAPE** – Mean Absolute Percentage Error
- **Adjusted R²** – R² penalized for predictors

### Clustering Metrics
- **Silhouette Score** – Cluster cohesion & separation
- **Inertia** – Within-cluster sum of squares
- **Davies-Bouldin Index** – Average similarity measure
- **Calinski-Harabasz Index** – Variance ratio criterion

---

## Document Template

Each algorithm folder contains:

```
Algorithm_Name/
├── README.md               # Main documentation page
├── METRICS.md              # Metric definitions & formulas
├── ASCII_DIAGRAMS.md       # Visual representations
├── EDGE_CASES.md           # Pitfalls & gotchas
└── INTERVIEW.md            # Interview questions & answers
```

---

## How to Use This Repository

1. **For Practitioners**: Navigate to your algorithm of interest to understand which metrics matter most for your use case and why.
2. **For Interview Prep**: Use the `INTERVIEW.md` files to test your knowledge across junior to staff-level questions.
3. **For Theory Deep-Dives**: Mathematical formulas and intuition are provided in every `METRICS.md`.

---

## Contributing

This is a living document. If you spot an error, missing metric, or want to add a new algorithm, please open an issue or submit a pull request.

---

> **Remember**: No single metric tells the whole story. Always choose evaluation metrics aligned with your business objective, data characteristics, and error tolerance.
