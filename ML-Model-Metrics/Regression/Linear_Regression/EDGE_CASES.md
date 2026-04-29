# Linear Regression – Edge Cases & Diagnostics

## Overview
Real-world data often violate the ideal assumptions of Linear Regression. This document covers diagnosis, implications, and remedies for common edge cases that practitioners encounter.

---

## 1. Multicollinearity

### Definition
Multicollinearity occurs when two or more predictors are highly correlated, making it difficult to isolate their individual effects on the response.

### Detection

#### Variance Inflation Factor (VIF)
$$\text{VIF}_j = \frac{1}{1 - R_j^2}$$
where $R_j^2$ is the $R^2$ from regressing $X_j$ on all other predictors.

**Interpretation:**
- VIF = 1: No correlation
- VIF > 5: Moderate multicollinearity
- VIF > 10: Severe multicollinearity → **Action required**

#### Correlation Matrix
```
           X₁      X₂      X₃      X₄
X₁       1.00    0.85    0.12    0.03
X₂       0.85    1.00    0.08    0.15
X₃       0.12    0.08    1.00    0.92  ← High correlation
X₄       0.03    0.15    0.92    1.00  ← with X₃
```

**Rule of thumb:** |r| > 0.8 indicates potential problem

#### Condition Number
$$\kappa = \sqrt{\frac{\lambda_{\max}}{\lambda_{\min}}}$$
where $\lambda$ are eigenvalues of correlation matrix

- $\kappa < 100$: No problem
- $100 \leq \kappa < 1000$: Moderate to strong
- $\kappa \geq 1000$: Severe multicollinearity

### Consequences
- **Coefficients become unstable:** Small data changes → large coefficient swings
- **Standard errors inflated:** $\text{SE}(\hat{\beta}_j)$ increases $\propto \sqrt{\text{VIF}}$
- **Significance tests unreliable:** Wide CIs → fail to reject $H_0$ even for important predictors
- **Wrong signs possible:** Positive relationship may show negative coefficient
- **Interpretation difficult:** Cannot isolate individual predictor effects

**Note:** Multicollinearity does **not** affect:
- Overall model fit ($R^2$, predictions)
- Predictions for data within training range

### Solutions

#### 1. Drop Redundant Variables
```python
# Drop variable with highest VIF iteratively
while max(VIF) > 10:
    drop variable with highest VIF
    recalculate VIF
```

#### 2. Combine Variables
- **Summation:** $X_{\text{new}} = X_1 + X_2$
- **Averaging:** $X_{\text{new}} = (X_1 + X_2)/2$
- **PCA:** Create orthogonal components
  ```python
  from sklearn.decomposition import PCA
  pca = PCA(n_components=0.95)  # Retain 95% variance
  X_pca = pca.fit_transform(X)
  ```

#### 3. Regularization
- **Ridge Regression:** Adds $L_2$ penalty → shrinks correlated coefficients together
  $$\hat{\beta}_{\text{ridge}} = \arg\min_\beta \left\{ \sum_{i=1}^n (y_i - X_i\beta)^2 + \lambda \sum_{j=1}^p \beta_j^2 \right\}$$
  - Keeps all variables
  - Stabilizes coefficients
  - Reduces variance at cost of bias

- **Elastic Net:** Combines $L_1$ (Lasso) + $L_2$ (Ridge)
  - Handles correlated groups better than Lasso

#### 4. Increase Sample Size
- More data reduces standard errors
- May not help if perfect collinearity exists

#### 5. Centering/Scaling
```python
X_centered = X - X.mean(axis=0)
```
- Removes correlation with intercept
- Doesn't fix multicollinearity among predictors

---

## 2. Heteroscedasticity

### Definition
Error variance is not constant: $Var(\epsilon_i) = \sigma_i^2$ varies with $i$

### Detection

#### Visual: Residual vs Fitted Plot
```
   Residual
    ↑
     |                          •
     |                       •     •
     |                    •           •
     |                 •                 ← Fan shape = heteroscedasticity
     |              •                       •
     |           •                              •
  0 ┼─────────────────────────────────────────────────→ Fitted
     |           •                              •
     |              •                       •
     |                 •                 •
     |                    •           •
     |                       •     •
     |                          •
```

#### Statistical Tests

**Breusch-Pagan Test**
1. Regress squared residuals on predictors: $e_i^2 = X_i\gamma + u_i$
2. Test statistic: $n \cdot R^2_u \sim \chi^2_p$
3. Reject null if p-value < 0.05 → heteroscedasticity present

**White Test** (more general)
- Regress $e_i^2$ on $X$, $X^2$, and $X_iX_j$ interactions
- More sensitive but loses power with many predictors

### Consequences
- **OLS estimators still unbiased** but no longer efficient
- **Standard errors biased** → incorrect p-values and CIs
- **Hypothesis tests invalid:** Type I error rates distorted
- **Confidence intervals too narrow/wide** depending on pattern

### Solutions

#### 1. Robust Standard Errors (Huber-White Sandwich Estimator)
$$\widehat{\text{Var}}(\hat{\beta}) = (X^TX)^{-1} \left( \sum_{i=1}^n x_i x_i^T e_i^2 \right) (X^TX)^{-1}$$

**Implementation:**
```python
import statsmodels.api as sm
model = sm.OLS(y, X).fit(cov_type='HC3')  # HC0, HC1, HC2, HC3 options
print(model.summary())  # Uses robust SEs
```

**Properties:**
- Consistent even under heteroscedasticity
- Valid inference without transforming data
- Slightly less efficient than GLS if structure known

#### 2. Weighted Least Squares (WLS)
If variance structure known: $Var(\epsilon_i) = \sigma^2 w_i$

$$\hat{\beta}_{\text{WLS}} = (X^T W X)^{-1} X^T W y$$
where $W = \text{diag}(1/w_1, ..., 1/w_n)$

**Implementation:**
```python
weights = 1 / fitted_variance  # from auxiliary regression
model = sm.WLS(y, X, weights=weights).fit()
```

#### 3. Variance-Stabilizing Transformations

| Error Structure | Transformation |
|----------------|----------------|
| $Var(y) \propto \mu$ | $\sqrt{y}$ or $\ln(y)$ |
| $Var(y) \propto \mu^2$ | $\ln(y)$ |
| $Var(y) \propto \mu^4$ | $1/y$ |

#### 4. Generalized Linear Models (GLM)
- Specify variance function explicitly
- Example: Poisson regression for count data ($Var \propto \mu$)

#### 5. Feasible GLS
1. Regress $|e_i|$ or $e_i^2$ on $X$ to estimate variance function
2. Use estimated weights in WLS
3. Iterate if needed

---

## 3. Autocorrelation

### Definition
Error terms are correlated: $Cov(\epsilon_i, \epsilon_j) \neq 0$ for $i \neq j$

**Common in:** Time series, spatial data, panel data

### Detection

#### Durbin-Watson Test
$$DW = \frac{\sum_{i=2}^n (e_i - e_{i-1})^2}{\sum_{i=1}^n e_i^2}$$

**Interpretation:**
- DW ≈ 2: No autocorrelation
- DW < 1.5: Positive autocorrelation (common)
- DW > 2.5: Negative autocorrelation

**Critical values:** Compare to $d_L$, $d_U$ tables (depends on $n$, $p$)

#### Visual: Residuals vs Time
```
   Residual
    ↑
     |   •       •       •       •       •
     |     \   /   \   /   \   /   \   /
     |      •       •       •       •
     |     /   \   /   \   /   \   /   \
     |    •       •       •       •
     |     \   /   \   /   \   /   \   /
  0 ┼─────────────────────────────────────────→ Time
     |    /   \   /   \   /   \   /   \   \
     |   •       •       •       •       •
     | /
```

### Consequences
- **OLS estimators still unbiased** but inefficient
- **Standard errors underestimated** → inflated Type I errors
- **$R^2$ overstated** → misleading goodness-of-fit
- **Confidence intervals too narrow**

### Solutions

#### 1. Cochrane-Orcutt Procedure (AR(1) errors)
Assume $\epsilon_t = \rho \epsilon_{t-1} + u_t$

1. Estimate $\rho$ from residuals: $\hat{\rho} = \frac{\sum e_t e_{t-1}}{\sum e_{t-1}^2}$
2. Transform data:
   $$y_t^* = y_t - \hat{\rho} y_{t-1}$$
   $$X_t^* = X_t - \hat{\rho} X_{t-1}$$
3. Run OLS on transformed data
4. Iterate until convergence

#### 2. Newey-West Standard Errors
- HAC (Heteroscedasticity and Autocorrelation Consistent) estimator
- Valid for unknown autocorrelation structure

```python
import statsmodels.stats.sandwich_covariance as sw
cov = sw.cov_hac(model, nlags=4)  # 4 lags typical
```

#### 3. Add Lagged Variables
$$y_t = \beta_0 + \beta_1 x_t + \gamma y_{t-1} + \epsilon_t$$
- Captures dynamics explicitly
- Reduces residual autocorrelation

#### 4. Time Series Models
- **ARIMA:** Autoregressive Integrated Moving Average
- **VAR:** Vector Autoregression (multiple series)
- **State Space:** Kalman filter approach

---

## 4. Nonlinearity

### Detection

#### Residual Patterns
```
   Residual
    ↑
     |           •       •       •
     |            \     / \     /
     |             \   /   \   /
     |              \ /     \ /
  0 ┼────────────────┼───────┼────────→ Fitted (U-shape)
     |              / \     / \
     |             /   \   /   \
     |            /     \ /     \
     |           •       •       •
```

**Patterns indicate:**
- U-shape: Quadratic relationship
- S-shape: Cubic or logistic
- Wave: Periodic component

#### Partial Residual Plots
Plot $\text{residual} + \hat{\beta}_j X_j$ vs $X_j$ for each predictor

### Solutions

#### 1. Polynomial Terms
$$y = \beta_0 + \beta_1 x + \beta_2 x^2 + \epsilon$$
```python
from sklearn.preprocessing import PolynomialFeatures
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)
```

**Warning:** Avoid high-degree polynomials → overfitting, Runge's phenomenon

#### 2. Splines
- **Linear splines:** Piecewise linear, continuous at knots
- **Cubic splines:** Piecewise cubic, smooth at knots

```python
from patsy import dmatrix
X_spline = dmatrix("bs(x, df=6, degree=3)", {"x": X})
```

#### 3. Transformations
- **Log:** $\ln(y)$ for exponential relationships
- **Box-Cox:** Optimal power transformation
  $$y^{(\lambda)} = \begin{cases} \frac{y^\lambda - 1}{\lambda} & \lambda \neq 0 \\ \ln(y) & \lambda = 0 \end{cases}$$

#### 4. Interaction Terms
$$y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \beta_3 (x_1 \times x_2) + \epsilon$$

#### 5. Nonparametric Regression
- **LOESS:** Local polynomial regression
- **GAM:** Generalized Additive Models
  $$y = \beta_0 + f_1(x_1) + f_2(x_2) + \epsilon$$

---

## 5. Outliers & Influential Points

### Types of Outliers

| Type | Description | Detection |
|------|-------------|-----------|
| **Y-outlier** | Unusual $y$ given $X$ | Large residual ($|e_i| > 3\hat{\sigma}$) |
| **X-outlier** | Unusual $X$ | High leverage ($h_{ii} > 2p/n$) |
| **Influential** | Changes coefficients substantially | High Cook's distance ($D_i > 1$) |

### Diagnostic Measures

#### Studentized Residuals
$$t_i = \frac{e_i}{\hat{\sigma}_{(-i)} \sqrt{1-h_{ii}}}$$
where $\hat{\sigma}_{(-i)}$ is residual SE without observation $i$

- |t_i| > 3: Potential outlier

#### Cook's Distance (reiterated)
$$D_i = \frac{e_i^2}{p \cdot \text{MSE}} \left( \frac{h_{ii}}{(1-h_{ii})^2} \right)$$

**Properties:**
- Measures change in $\hat{\beta}$ when omitting observation $i$
- Sum of scaled squared differences in fitted values
- $D_i > 1$: Highly influential
- $D_i > 4/n$: Worth investigating

#### DFFITS
$$\text{DFFITS}_i = \frac{\hat{y}_i - \hat{y}_{i(-i)}}{\hat{\sigma}_{(-i)} \sqrt{h_{ii}}}$$
- Change in fitted value scaled by SE
- |DFFITS| > $2\sqrt{p/n}$: Influential

#### DFBETAS
$$\text{DFBETAS}_{ij} = \frac{\hat{\beta}_j - \hat{\beta}_{j(-i)}}{\text{SE}(\hat{\beta}_{j(-i)})}$$
- Change in coefficient $j$ when omitting $i$
- $|\text{DFBETAS}| > 2/\sqrt{n}$: Influential

### Impact on Results

| Scenario | Effect on Coefficients | Effect on Inference |
|---------|------------------------|---------------------|
| Y-outlier (low leverage) | Small bias | Inflated residual variance |
| Y-outlier (high leverage) | Large bias, pulls line | Severely biased SEs |
| X-outlier (aligned) | Minimal | Minimal |
| X-outlier (non-aligned) | Moderate bias | Biased SEs |

### Treatment Strategies

#### 1. Verify Data Quality
```python
# Check for data entry errors
print("Suspicious observations:")
print(df[(np.abs(residuals) > 3*sigma) | (leverage > 2*p/n)])
```

#### 2. Winsorization
- Replace extreme values with percentiles (e.g., 1st and 99th)
- Less aggressive than deletion

#### 3. Robust Regression
- **Least Absolute Deviations (LAD):** Minimizes $\sum |e_i|$ (median regression)
- **M-estimation:** Huber, Tukey bisquare loss functions
- **MM-estimation:** High breakdown point (50%) while maintaining efficiency

```python
import statsmodels.formula.api as smf
model = smf.rlm('y ~ x1 + x2', data=df, M=sm.robust.norms.HuberT())
```

#### 4. Remove + Report
- Remove only if verified as erroneous
- Report results with and without influential points
- Document removal criteria

#### 5. Use Influence-Conscious Methods
- **Cook's distance cutoff:** $D_i < 4/n$
- **DFBETAS cutoff:** $|\text{DFBETAS}| < 2/\sqrt{n}$

---

## 6. Extrapolation Risks

### Problem
Predicting outside training data range → unreliable

```
    y
    ↑
    |
    |                        Training data
    |                           •••
    |                         •     •
    |                       •         •
    |                     •             •
    |                   •                 •
 50 |                 •                     •
    |               •                         •
    |             •                             •
    |          •                                   •
    |       •                                       •
  0 ┼───────┬─────────────────────────────────────────────────────────────→ x
    |       •                                       •
    |          •                                   •
    |             •                             •
    |               •                         •
 -50|                 •                     •
    |                   •                 •
    |                     •             •
    |                       •         •
    |                         •     •
-100|                            •••
    |                      ❌ Extrapolation zone
    +─────────────────────────────────────────────────────────────────────→
```

### Why Dangerous
- Prediction intervals widen dramatically
- Model structure may not hold outside observed range
- Leverage $h_{ii} \rightarrow 1$ → extreme influence on fit
- No data to validate assumptions

### Mitigation
1. **Collect data in prediction region** before extrapolating
2. **Use subject-matter knowledge** to constrain model
3. **Report extrapolation clearly** with wide prediction intervals
4. **Use domain-based models** (e.g., physical laws)
5. **Sensitivity analysis:** Compare multiple extrapolation approaches

---

## 7. Small Sample Bias

### Issues with Small $n$

#### Degrees of Freedom Problem
- Estimating $p$ parameters requires substantial data
- Rule of thumb: $n \geq 10-20$ per predictor
- Small $n$ → unstable estimates, overfitting

#### Normality Assumption Critical
- Large $n$: CLT protects inference (robust to non-normality)
- Small $n$: Non-normality → invalid p-values, CIs

#### Selection Bias
- Small samples → chance findings
- Type I error inflation in variable selection

### Diagnostic: Effective Sample Size
$$n_{\text{eff}} = \frac{n}{1 + \frac{p}{n}} = \frac{n^2}{n + p}$$

### Solutions
1. **Penalized regression:** Ridge, Lasso reduce overfitting
2. **Bayesian methods:** Incorporate prior information
3. **Exact methods:** Permutation tests, bootstrap CIs
4. **Collect more data:** Most straightforward solution
5. **Simpler models:** Reduce $p$ via theory

---

## 8. Measurement Error in X (Attenuation Bias)

### Classical Errors-in-Variables Model
$$y = \beta_0 + \beta_1 x^* + \epsilon$$
$$x = x^* + u$$
where $u$ = measurement error, $Cov(x^*, u) = 0$

### Attenuation Formula (Simple Regression)
$$\text{plim } \hat{\beta}_1 = \beta_1 \cdot \frac{\sigma_{x^*}^2}{\sigma_{x^*}^2 + \sigma_u^2} = \beta_1 \cdot \lambda$$
where $\lambda$ = reliability ratio < 1

**Consequence:** Coefficient biased **toward zero** (attenuation)

### Multiple Regression Case
More complex: bias depends on correlation structure
- If all predictors measured with error → all coefficients attenuated
- Bias can be toward or away from zero

### Detection
- Reliability study (test-retest, parallel forms)
- Comparison with "gold standard" measurement
- Residual plots showing systematic patterns

### Solutions

#### 1. Instrumental Variables
Find instrument $Z$ such that:
- $Cov(Z, x^*) \neq 0$ (relevant)
- $Cov(Z, \epsilon) = 0$ (exogenous)
- $Cov(Z, u) = 0$ (excluded)

#### 2. Errors-in-Variables Models
- **Deming regression:** Accounts for error in both $X$ and $Y$
- **Structural equation modeling:** Latent variable approach

#### 3. Repeated Measurements
$$\bar{x} = \frac{1}{k}\sum_{j=1}^k x_j \Rightarrow \text{Var}(\bar{x}) = \sigma_{x^*}^2 + \frac{\sigma_u^2}{k}$$
- Average multiple measures → reduces attenuation
- Estimate reliability from repeated measures

#### 4. Bounding Analysis
Calculate bounds for coefficient under various reliability assumptions

---

## 9. High-Dimensional: $N < p$

### Problem
More predictors than observations → $X^TX$ singular, no unique OLS solution

### Common in
- Genomics (thousands of genes, dozens of samples)
- Text analysis (thousands of words, hundreds of documents)
- Image analysis (millions of pixels, limited samples)

### Solutions

#### 1. Regularization
- **Lasso:** $L_1$ penalty → sparse solutions
  $$\hat{\beta} = \arg\min_\beta \left\{ \|y - X\beta\|^2 + \lambda \|\beta\|_1 \right\}$$
  - Performs variable selection
  - At most $n$ non-zero coefficients

- **Ridge:** $L_2$ penalty → all coefficients non-zero
  - Handles $N < p$ via $X^TX + \lambda I$ invertible

- **Elastic Net:** Combines both
  - Better for correlated predictors

#### 2. Dimension Reduction
- **PCA regression:** Regress $y$ on principal components
- **PLS:** Partial Least Squares (supervised)

#### 3. Feature Selection
- **Stepwise:** Forward/backward selection
- **LARS:** Least Angle Regression
- **Stability selection:** Random subsampling

#### 4. Bayesian Methods
- **Spike-and-slab:** Mixture prior for selection
- **Horseshoe:** Heavy-tailed prior, good for sparse signals

---

## 10. Overfitting with Many Features

### Symptoms
- Training error ↓, validation error ↑
- $R^2$ near 1.0, adjusted $R^2$ much lower
- Coefficients have implausible magnitudes/signs
- Model fails on new data

### Prevention

#### 1. Cross-Validation
- **K-fold CV:** Partition data $K$ times
- **Leave-one-out CV:** Special case, $K=n$
- Choose model minimizing CV error

#### 2. Information Criteria
- **AIC:** Better for prediction
- **BIC:** Better for true model selection (stronger penalty)

#### 3. Early Stopping
- Monitor validation error during feature addition
- Stop when validation error increases

#### 4. Parsimony Principle (Occam's Razor)
- Prefer simpler models with similar performance
- "All models are wrong, but some are useful" – Box

#### 5. Regularization Path
- Fit models across $\lambda$ range
- Choose $\lambda$ via cross-validation

---

## 11. Scale Sensitivity

### Problem
Different units → coefficients incomparable
- Income ($) vs. Age (years) vs. Education (categories)
- Gradient descent convergence depends on scale
- Regularization penalizes unfairly

### Standardization
$$z = \frac{x - \mu_x}{\sigma_x}$$

**Effects on output:**
- Intercept: $\hat{\beta}_0 = \bar{y}$ (unchanged mean prediction)
- Coefficients: Directly comparable across features
- Standardized coefficient = change in $y$ (SD units) per $x$ (SD unit)

### When to Standardize
- **Yes:** Lasso/Ridge, gradient descent, PCA, comparing coefficients
- **No:** Interpretation in original units required
- **Categorical:** Usually not standardized (use dummy coding)

### Robust Scaling
For outliers:
```python
from sklearn.preprocessing import RobustScaler
scaler = RobustScaler()  # Uses median, IQR
X_scaled = scaler.fit_transform(X)
```

---

## Diagnostic Checklist

### Before Model Fitting
- [ ] Check for missing data, outliers, data entry errors
- [ ] Examine correlations among predictors (VIF, correlation matrix)
- [ ] Assess linearity (scatterplots, partial plots)
- [ ] Consider transformations if needed

### After Model Fitting
- [ ] Residual vs fitted plot (linearity, homoscedasticity)
- [ ] Normal Q-Q plot (normality)
- [ ] Residuals vs time/order (autocorrelation)
- [ ] Leverage plot (high-leverage points)
- [ ] Cook's distance (influential observations)
- [ ] Scale-Location plot (heteroscedasticity)

### Model Comparison
- [ ] Training vs validation error (overfitting)
- [ ] Cross-validation RMSE
- [ ] Adjusted $R^2$, AIC, BIC
- [ ] Prediction intervals coverage

### Final Validation
- [ ] Holdout set performance
- [ ] Sensitivity analysis (remove influential points)
- [ ] Check stability (bootstrap coefficients)
- [ ] Business/domain sense-check

---

## References

1. **Belsley, Kuh, & Welsch (1980):** Regression Diagnostics – Identifying Influential Data
2. **White (1980):** Heteroscedasticity-Consistent Covariance Matrix Estimator
3. **Durbin & Watson (1950):** Testing Serial Correlation
4. **Box & Cox (1964):** Transformations for Normality
5. **Tibshirani (1996):** Regression Shrinkage and Selection via Lasso
6. **Hoaglin & Welsch (1978):** The Hat Matrix in Regression and ANOVA

---

*Last updated: April 2026*