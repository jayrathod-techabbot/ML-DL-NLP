# Linear Regression – Metrics & Statistical Foundations

## Overview
Linear Regression models the relationship between a dependent variable $y$ and $p$ independent variables $X$ via the linear equation:

$$y = X\beta + \epsilon$$

where $\epsilon \sim N(0, \sigma^2)$ is the error term.

---

## 1. OLS Assumptions

### 1.1 Linearity
**Requirement:** The relationship between predictors and response is linear.
- **Check:** Residual vs. fitted plots should show no systematic pattern
- **Violation:** Nonlinear patterns in residuals indicate model misspecification
- **Fix:** Transform variables (log, sqrt, polynomial), add interaction terms, or use nonlinear models

### 1.2 Independence (No Autocorrelation)
**Requirement:** Error terms are uncorrelated: $Cov(\epsilon_i, \epsilon_j) = 0$ for $i \neq j$
- **Check:** Durbin-Watson statistic (values near 2 indicate no autocorrelation)
- **Violation:** Common in time series data (positive autocorrelation)
- **Fix:** Add lag variables, use time series models (ARIMA), or apply Newey-West standard errors

### 1.3 Homoscedasticity
**Requirement:** Constant error variance: $Var(\epsilon_i) = \sigma^2$ for all $i$
- **Check:** Residual vs. fitted plot – funnel shape indicates heteroscedasticity
- **Violation:** Standard errors are biased, affecting hypothesis tests
- **Tests:** Breusch-Pagan test, White test
- **Fix:** Robust standard errors (Huber-White), weighted least squares, or transform response variable

### 1.4 Normality of Errors
**Requirement:** $\epsilon \sim N(0, \sigma^2)$
- **Check:** Q-Q plot, Shapiro-Wilk test, Jarque-Bera test
- **Violation:** Affects confidence intervals and p-values (especially in small samples)
- **Fix:** Transform response variable, use bootstrapping for inference, or apply GLM

**Note:** Normality is **not** required for coefficient estimation (OLS still BLUE under Gauss-Markov), but essential for valid inference in small samples.

---

## 2. MSE Minimization

### Objective Function
Minimize the Sum of Squared Residuals (SSR):

$$\text{SSR} = \sum_{i=1}^n (y_i - \hat{y}_i)^2 = \sum_{i=1}^n (y_i - X_i\beta)^2$$

$$\text{MSE} = \frac{1}{n} \sum_{i=1}^n (y_i - \hat{y}_i)^2$$

$$\text{RMSE} = \sqrt{\text{MSE}} = \sqrt{\frac{1}{n} \sum_{i=1}^n (y_i - \hat{y}_i)^2}$$

### Properties
- Penalizes large errors quadratically (sensitive to outliers)
- Differentiable, convex optimization problem
- Units: squared units of $y$ (MSE) or same units as $y$ (RMSE)

---

## 3. OLS Closed-Form Solution

### Normal Equations
$$\hat{\beta} = (X^TX)^{-1}X^Ty$$

### Derivation
Minimize SSR w.r.t. $\beta$:

$$\frac{\partial \text{SSR}}{\partial \beta} = -2X^T(y - X\beta) = 0$$
$$X^TX\beta = X^Ty$$
$$\hat{\beta} = (X^TX)^{-1}X^Ty$$

### Conditions for Solution
- $X^TX$ must be invertible (full column rank)
- Requires $n \geq p$ (more observations than parameters)
- No perfect multicollinearity

### Computational Complexity
- Matrix inversion: $O(p^3)$
- For large $p$ or near-singular $X^TX$, use QR decomposition or SVD:
  $$\hat{\beta} = V\Sigma^{-1}U^Ty \quad \text{(from SVD: } X = U\Sigma V^T\text{)}$$

---

## 4. R² (Coefficient of Determination)

### Definition
$$R^2 = 1 - \frac{\text{SSR}}{\text{SST}} = 1 - \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{\sum_{i=1}^n (y_i - \bar{y})^2}$$

where:
- SSR = Sum of Squared Residuals
- SST = Total Sum of Squares
- SSE = Explained Sum of Squares = SST - SSR

### Decomposition
$$\text{SST} = \text{SSR} + \text{SSE}$$
$$\sum(y_i - \bar{y})^2 = \sum(y_i - \hat{y}_i)^2 + \sum(\hat{y}_i - \bar{y})^2$$

### Properties
- Range: $0 \leq R^2 \leq 1$ (or negative for worse-than-mean models)
- **Interpretation:** Proportion of variance in $y$ explained by the model
- **Problem:** Always increases (never decreases) when adding predictors → overfitting

---

## 5. Adjusted R²

### Formula
$$\bar{R}^2 = 1 - \frac{\text{SSR}/(n-p-1)}{\text{SST}/(n-1)} = 1 - (1 - R^2)\frac{n-1}{n-p-1}$$

### Properties
- **Penalizes** unnecessary predictors
- Can **decrease** when adding irrelevant variables
- Range: $-\infty < \bar{R}^2 \leq 1$
- **Use:** Model selection criterion (higher = better, penalizing complexity)

---

## 6. Residual Analysis

### Diagnostic Plots

1. **Residuals vs Fitted:** Check linearity & homoscedasticity
2. **Normal Q-Q:** Check normality assumption
3. **Scale-Location (√|residuals| vs Fitted):** Check homoscedasticity
4. **Residuals vs Leverage:** Identify influential points

### Residual Statistics
- **Mean of residuals:** $\bar{e} = 0$ (by construction with intercept)
- **Standardized residuals:** $e_i^* = \frac{e_i}{\hat{\sigma}\sqrt{1-h_{ii}}}$
- **Studentized residuals:** Use leave-one-out estimate of $\sigma$

---

## 7. RMSE vs MAE vs MAPE

| Metric | Formula | Properties | Use Case |
|--------|---------|------------|----------|
| **MSE** | $\frac{1}{n}\sum e_i^2$ | Sensitive to outliers, differentiable | General use, theoretical work |
| **RMSE** | $\sqrt{\text{MSE}}$ | Same units as $y$, outlier-sensitive | Interpretable error measure |
| **MAE** | $\frac{1}{n}\sum |e_i|$ | Robust to outliers, not differentiable | Outlier-prone data |
| **MAPE** | $\frac{100\%}{n}\sum \left|\frac{e_i}{y_i}\right|$ | Scale-independent, undefined if $y_i=0$ | Business forecasting |
| **sMAPE** | $\frac{200\%}{n}\sum \frac{|e_i|}{|y_i|+|\hat{y}_i|}$ | Bounded [0, 200%], symmetric | Forecasting competitions |

### Median Absolute Error
$$\text{MedAE} = \text{median}(|e_i|)$$
- Extremely robust to outliers

---

## 8. Model Selection Criteria: AIC & BIC

### Akaike Information Criterion (AIC)
$$\text{AIC} = 2k - 2\ln(\hat{L})$$

For linear regression (with known $\sigma^2$):
$$\text{AIC} = n\ln\left(\frac{\text{SSR}}{n}\right) + 2k + C$$

where $k$ = number of parameters, $C$ = constant

### Bayesian Information Criterion (BIC)
$$\text{BIC} = k\ln(n) - 2\ln(\hat{L})$$

For linear regression:
$$\text{BIC} = n\ln\left(\frac{\text{SSR}}{n}\right) + k\ln(n) + C$$

### Comparison
| Criterion | Penalty | Goal | Preference |
|-----------|---------|------|------------|
| **AIC** | $2k$ | Prediction accuracy | Smaller AIC |
| **BIC** | $k\ln(n)$ | True model identification | Smaller BIC |

- BIC penalizes complexity more heavily (especially for large $n$)
- Both assume i.i.d. errors and correct model specification
- **Use:** Cross-validation is generally preferred for predictive modeling

---

## 9. Confidence Intervals for Coefficients

### Standard Error of Coefficient
$$\text{SE}(\hat{\beta}_j) = \hat{\sigma}\sqrt{(X^TX)^{-1}_{jj}}$$

where $\hat{\sigma}^2 = \frac{\text{SSR}}{n-p-1}$ (residual variance)

### $(1-\alpha)$ Confidence Interval
$$\hat{\beta}_j \pm t_{\alpha/2, n-p-1} \cdot \text{SE}(\hat{\beta}_j)$$

### Interpretation
"We are 95% confident that the true coefficient $\beta_j$ lies within this interval." 

- **Narrow CI:** Precise estimate (large $n$, low variance)
- **Wide CI:** Uncertain estimate (small $n$, high multicollinearity, high residual variance)
- **Includes zero:** Fail to reject $H_0: \beta_j = 0$ at significance level $\alpha$

---

## 10. Prediction Intervals

### For New Observation $x_0$
$$\hat{y}_0 \pm t_{\alpha/2, n-p-1} \cdot \hat{\sigma} \sqrt{1 + x_0^T(X^TX)^{-1}x_0}$$

### Breakdown
- $\hat{\sigma}$: Residual standard error
- $x_0^T(X^TX)^{-1}x_0$: Uncertainty in estimated mean
- $1$: Irreducible error variance $\sigma^2$

### Comparison
| Interval Type | Formula Width | Purpose |
|---------------|---------------|---------|
| **Confidence** | $\hat{\sigma}\sqrt{x_0^T(X^TX)^{-1}x_0}$ | Uncertainty in **mean response** |
| **Prediction** | $\hat{\sigma}\sqrt{1 + x_0^T(X^TX)^{-1}x_0}$ | Uncertainty in **individual prediction** |

**Key:** Prediction intervals are always wider (include irreducible error)

---

## 11. Scale-Dependence Issues

### Problems
- **MSE/RMSE:** Scale-dependent (cannot compare across different units)
- **Coefficients:** Interpret magnitude depends on scale of $X$
- **Regularization:** Ridge/Lasso sensitive to feature scales

### Solutions

#### 1. Standardization
$$X_{std} = \frac{X - \mu_X}{\sigma_X}$$
$$y_{std} = \frac{y - \mu_y}{\sigma_y}$$

**Benefits:**
- Coefficients comparable across features
- RMSE in units of standard deviations
- Faster convergence for gradient descent

#### 2. Relative Metrics
- **Normalized RMSE (NRMSE):** $\frac{\text{RMSE}}{y_{\max} - y_{\min}}$ or $\frac{\text{RMSE}}{\bar{y}}$
- **Coefficient of Variation (CV):** $\frac{\text{RMSE}}{|\bar{y}|}$

#### 3. Interpretability Metrics
- **R²:** Scale-independent (proportion of variance)
- **MAE / MAD:** Median-relative error measures

---

## 12. Model Comparison Guidelines

### For Inference
- Check OLS assumptions rigorously
- Report coefficients with CIs
- Use Adjusted R², AIC, BIC for variable selection
- Conduct residual diagnostics

### For Prediction
- Use cross-validated RMSE/MAE
- Compare against baseline (mean model)
- Prefer simpler models (Occam's razor)
- Validate on holdout set

### Red Flags
- $R^2$ near 1.0 with complex model → likely overfitting
- Residual patterns → model misspecification
- High leverage + high residual → influential outlier
- VIF > 10 → severe multicollinearity
- Durbin-Watson far from 2 → autocorrelation

---

## References & Further Reading

1. **Gauss-Markov Theorem:** OLS is BLUE (Best Linear Unbiased Estimator) under assumptions
2. **Cook (1977):** Detection of influential observations
3. **White (1980):** Heteroscedasticity-consistent covariance matrix estimator
4. **Durbin & Watson (1950):** Testing for autocorrelation
5. **Burnham & Anderson (2002):** Model selection and multimodel inference

---

*Last updated: April 2026*