# Regression Algorithms – Metrics Repository

Comprehensive evaluation metrics for regression models predicting continuous values.

---

## Algorithms in This Section

- **Linear Regression** – Ordinary Least Squares baseline.
- **Ridge & Lasso** – Regularized linear models (L2/L1).
- **Support Vector Regression (SVR)** – Margin-based regression with kernels.
- **Decision Tree Regressor** – Piecewise constant non-linear model.
- **Random Forest Regressor** – Ensemble of tree regressors.
- **XGBoost Regressor** – Gradient boosted trees for regression.

---

## Metric Categories

**Error-based**: MSE, RMSE, MAE – measure absolute deviation.
**Relative**: MAPE, RMSPE – percentage errors for business context.
**Variance-explained**: R², Adjusted R² – proportion of variance captured.
**Probabilistic**: Log-likelihood, CRPS – for distributions, not point estimates.

---

## Shared Challenges

- **Scale-dependence**: MSE/RMSE/MAE units match target → need calibration.
- **Outlier sensitivity**: MSE worst, MAE best, Huber compromise.
- **Heteroscedasticity**: Unequal variance → weighted least squares.
- **Non-linearity**: Residuals should be pattern-free.
- **Autocorrelation**: Time series residuals correlated → invalid SEs.

---

## For Algorithm-Specific Details

Navigate to each algorithm's folder for:
- **METRICS.md** – Formulas, derivations, algorithmic nuances
- **ASCII_DIAGRAMS.md** – Visualizations
- **EDGE_CASES.md** – Pitfalls & diagnostics
- **INTERVIEW.md** – Curated interview Q&A

---

**Key takeaway**: Always evaluate regression models on **both** scale-dependent (RMSE) and scale-independent (R²) metrics. Check **residual diagnostics** (plots, tests) to validate assumptions.
