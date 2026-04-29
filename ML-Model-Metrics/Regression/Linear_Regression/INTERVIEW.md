# Linear Regression – Interview Questions (Junior → Staff)

## Overview
30 essential Linear Regression questions spanning mathematical foundations, practical diagnostics, edge cases, and real-world application. Questions progress from foundational (Junior) to advanced architectural decisions (Staff).

---

## 1. OLS & Mathematical Foundations

### Q1: Derive the OLS closed-form solution. What assumptions guarantee it exists?

**Answer:**
Minimize SSR = $\sum (y_i - X_i\beta)^2$:

$$\frac{\partial \text{SSR}}{\partial \beta} = -2X^T(y - X\beta) = 0$$
$$X^TX\beta = X^Ty$$
$$\hat{\beta} = (X^TX)^{-1}X^Ty$$

**Existence requires:**
- $n \geq p$ (at least as many observations as parameters)
- $X$ full column rank (no perfect multicollinearity)
- $X^TX$ invertible (determinant ≠ 0)

**Follow-up:** What if $X^TX$ is singular? Use SVD, QR decomposition, or regularization (Ridge).

---

### Q2: Prove OLS is unbiased under Gauss-Markov assumptions.

**Answer:**
$$E[\hat{\beta}] = E[(X^TX)^{-1}X^Ty] = E[(X^TX)^{-1}X^T(X\beta + \epsilon)]$$
$$= E[(X^TX)^{-1}X^TX\beta + (X^TX)^{-1}X^T\epsilon]$$
$$= \beta + (X^TX)^{-1}X^T E[\epsilon] = \beta + 0 = \beta$$

Requires $E[\epsilon|X] = 0$ (exogeneity).

---

### Q3: State the Gauss-Markov theorem. Why is it important?

**Answer:**
Under assumptions (linearity, exogeneity, homoscedasticity, no autocorrelation), OLS is:
- **B**est (minimum variance)
- **L**inear (in $y$)
- **U**nbiased (BLUE) estimator

No other linear unbiased estimator has lower variance. Critical for efficient inference without distributional assumptions.

---

### Q4: When does OLS lose BLUE property? Give examples.

**Answer:**
1. **Heteroscedasticity:** OLS still unbiased but inefficient; use robust SEs
2. **Autocorrelation:** OLS unbiased but SEs biased; use Newey-West
3. **Endogeneity ($E[X\epsilon] \neq 0$):** OLS biased → use IV, 2SLS
4. **Nonlinearity:** Model misspecification → add terms, transform

---

## 2. Coefficients & Interpretation

### Q5: Interpret a coefficient in a log-level model.

**Model:** $\ln(y) = \beta_0 + \beta_1 x + \epsilon$

**Answer:**
A 1-unit increase in $x$ → $(100 \times \beta_1)\%$ change in $y$ (approximately, for small $\beta_1$).

Exact: $\%\Delta y = 100 \times (e^{\beta_1} - 1) \approx 100\beta_1$ when $\beta_1$ small.

---

### Q6: Interpret a coefficient in a level-level model.

**Model:** $y = \beta_0 + \beta_1 x + \epsilon$

**Answer:**
A 1-unit increase in $x$ → $\beta_1$ unit increase in $y$, holding other variables constant.

---

### Q7: What does the intercept represent? When is it meaningless?

**Answer:**
Expected value of $y$ when all $X = 0$.

**Meaningless when:**
- $X=0$ outside data range (no observational support)
- Predictors are centered → intercept = mean of $y$
- Purely for computational convenience

---

### Q8: How do you handle categorical variables? Explain dummy variable trap.

**Answer:**
**Dummy coding:** Create $k-1$ binary variables for $k$ categories.

**Dummy variable trap:** Including all $k$ dummies + intercept → perfect multicollinearity (columns sum to intercept column).

**Solution:** Drop one category (reference group) or drop intercept.

**Example:** Education [HighSchool, College, PhD] → encode [IsCollege, IsPhD]; HighSchool = baseline.

---

## 3. R² & Model Fit

### Q9: Derive $R^2$ from variance decomposition.

**Answer:**
$$\text{SST} = \sum (y_i - \bar{y})^2$$
$$\text{SST} = \sum (y_i - \hat{y}_i + \hat{y}_i - \bar{y})^2$$
$$= \sum (y_i - \hat{y}_i)^2 + \sum (\hat{y}_i - \bar{y})^2 + 2\sum (y_i - \hat{y}_i)(\hat{y}_i - \bar{y})$$

Cross-term = 0 because $\sum e_i(\hat{y}_i - \bar{y}) = 0$ (normal equations).

Thus: $$\text{SST} = \text{SSR} + \text{SSE}$$
$$R^2 = \frac{\text{SSE}}{\text{SST}} = 1 - \frac{\text{SSR}}{\text{SST}}$$

---

### Q10: Why does $R^2$ always increase when adding predictors?

**Answer:**
Adding a predictor never increases SSR. New predictor captures some variation in $y$, even if random:

- If predictor explains nothing → coefficient ≈ 0, SSR unchanged
- If predictor explains something → SSR decreases
- In sample, SSR can never increase → $R^2$ never decreases

**Consequence:** Overfitting → use adjusted $R^2$ or cross-validation.

---

### Q11: Derive and interpret adjusted $R^2$.

**Answer:**
$$\bar{R}^2 = 1 - \frac{\text{SSR}/(n-p-1)}{\text{SST}/(n-1)}$$

**Interpretation:**
- Estimates population $R^2$ (out-of-sample fit)
- Penalizes adding irrelevant predictors
- Can be negative (worse than mean model)

**Derivation:** Adjust for degrees of freedom – unbiased estimate of error variance:
$$\hat{\sigma}^2 = \frac{\text{SSR}}{n-p-1}$$
Compare to total variance estimate: $$\frac{\text{SST}}{n-1}$$

---

### Q12: When would $R^2$ be misleading?

**Answer:**
1. **Nonlinear relationships:** Low $R^2$ but good predictions
2. **Outliers:** Inflate/deflate $R^2$ dramatically
3. **Restricted range:** Low variance in $X$ → low $R^2$ even with strong relationship
4. **Overfitting:** High $R^2$ but poor out-of-sample performance
5. **Different samples:** $R^2$ not comparable across different $y$ distributions

---

## 4. MSE vs MAE

### Q13: Compare MSE and MAE. When would you use each?

**MSE:** $\frac{1}{n}\sum (y_i - \hat{y}_i)^2$
- Sensitive to outliers (quadratic penalty)
- Differentiable → easy optimization
- Units: squared units of $y$
- Estimates conditional mean

**MAE:** $\frac{1}{n}\sum |y_i - \hat{y}_i|$
- Robust to outliers (linear penalty)
- Not differentiable at 0 → harder optimization
- Units: same as $y$
- Estimates conditional median

**Use:**
- **MSE:** Outliers are noise, symmetric errors, theoretical work
- **MAE:** Outliers are real, asymmetric loss, robustness needed

---

### Q14: Why does MSE penalize large errors more than MAE?

**Answer:**
If error increases from 1 to 2:
- MSE: penalty increases from 1 to 4 (4×)
- MAE: penalty increases from 1 to 2 (2×)

Quadratic penalty forces model to fit extremes closely, even at cost of overall fit. Optimal MSE prediction is **mean**, optimal MAE is **median**.

---

### Q15: What about MAPE? Pros/cons?

**MAPE:** $\frac{100\%}{n}\sum |\frac{y_i - \hat{y}_i}{y_i}|$

**Pros:**
- Scale-independent (% error)
- Intuitive for business stakeholders

**Cons:**
- Undefined if $y_i = 0$
- Asymmetric: under-predicting penalized more when $y$ small
- Biased toward small predictions (to avoid large % errors)
- Explodes when $y$ near 0

**Use:** Only when $y > 0$ and relative error matters more than absolute.

---

## 5. Residual Assumptions

### Q16: List and explain OLS assumptions.

**Answer:**
1. **Linearity:** $E[y|X] = X\beta$ (check: residual plots)
2. **Independence:** $Cov(\epsilon_i, \epsilon_j) = 0$ (check: DW test, time plot)
3. **Homoscedasticity:** $Var(\epsilon_i) = \sigma^2$ constant (check: residual vs fitted)
4. **Normality:** $\epsilon \sim N(0, \sigma^2)$ (check: Q-Q plot) – needed for inference in small samples
5. **No perfect multicollinearity:** $X^TX$ invertible
6. **Exogeneity:** $E[\epsilon|X] = 0$ (check: omitted variable bias)

**Gauss-Markov (1-3,5,6):** OLS is BLUE
**Full (1-6):** Inference (t-tests, F-tests, CIs) valid

---

### Q17: How do you check linearity assumption? What if violated?

**Answer:**
**Checks:**
- Residual vs fitted plot: should be random scatter
- Partial regression plots for each predictor
- Component-plus-residual plots

**If violated:**
1. Add polynomial terms ($x^2$, $x^3$)
2. Transform variables (log, sqrt, Box-Cox)
3. Add interaction terms
4. Use splines
5. Switch to nonlinear/generalized additive models

---

### Q18: Normality assumption: necessary or optional? Why?

**Answer:**
**Optional for estimation, necessary for small-sample inference:**
- **Estimation:** OLS unbiased/consistent without normality (Gauss-Markov)
- **Inference (small $n$):** t-tests, F-tests, CIs require normality for exact distributions
- **Inference (large $n$):** CLT kicks in → tests robust to non-normality
- **Prediction intervals:** Need normality regardless of $n$

**Use:** Bootstrap if non-normal and small $n$.

---

### Q19: What patterns in residuals indicate assumption violations?

**Answer:**
- **Funnel shape:** Heteroscedasticity → transform $y$ or use robust SE
- **Curve/U-shape:** Nonlinearity → add polynomial/spline terms
- **Trend over time:** Autocorrelation → use time series methods
- **Heavy tails in Q-Q:** Non-normal errors → transform $y$
- **Outliers:** High leverage/influential points → investigate, remove, or robust regression

---

## 6. Multicollinearity

### Q20: How do you detect multicollinearity?

**Answer:**
1. **Correlation matrix:** |r| > 0.8 between predictors
2. **VIF (Variance Inflation Factor):** $\text{VIF}_j = \frac{1}{1-R_j^2}$; VIF > 5 (moderate), > 10 (severe)
3. **Condition number:** $\kappa = \sqrt{\lambda_{\max}/\lambda_{\min}}$; > 30 (moderate), > 100 (severe)
4. **Symptoms:** Coefficient signs contrary to theory, unstable estimates, high SEs, insignificant t-stats for overall significant F-test

---

### Q21: Multicollinearity found. What are your options?

**Answer:**
1. **Do nothing:** If prediction focus only, multicollinearity doesn't hurt predictions
2. **Drop variables:** Remove redundant predictors (highest VIF)
3. **Combine:** Create index, sum, average of correlated variables
4. **PCA/Factor analysis:** Orthogonal components
5. **Regularization:** Ridge regression shrinks correlated coefficients together
6. **Increase sample size:** Reduces SE inflation (but doesn't fix fundamental issue)
7. **Centering:** Removes correlation with intercept (helps interpretation)

**Trade-off:** Interpretability vs. stability vs. prediction accuracy

---

### Q22: Does multicollinearity affect predictions?

**Answer:**
**Within training range:** No, if relationships stable
- Predictions remain accurate for data similar to training
- Linear combinations of correlated predictors stable

**Extrapolation:** Yes, dangerous
- Coefficients unstable → predictions unreliable outside observed region
- High leverage points amplify errors

**Inference:** Yes, severely
- Cannot isolate individual predictor effects
- Standard errors inflated → hypothesis tests invalid

---

## 7. Heteroscedasticity

### Q23: How do you detect heteroscedasticity?

**Answer:**
1. **Visual:** Residual vs fitted plot – funnel shape
2. **Breusch-Pagan test:** Regress $e_i^2$ on $X$; $nR^2 \sim \chi^2_p$
3. **White test:** Regress $e_i^2$ on $X$, $X^2$, $X_iX_j$
4. **Scale-Location plot:** Plot $\sqrt{|e_i|}$ vs fitted; should be flat

---

### Q24: Heteroscedasticity detected. Solutions?

**Answer:**
1. **Robust SE (Huber-White sandwich):** Keep OLS coefficients, fix SEs for inference
2. **Weighted Least Squares (WLS):** If variance structure known, weight by $1/\sigma_i^2$
3. **Transform $y$:** Log, sqrt, or Box-Cox to stabilize variance
4. **GLM:** Specify variance function (e.g., Gamma for positive continuous)
5. **Feasible GLS:** Estimate variance function from data, iterate

**Quick fix:** Use robust SEs (almost always available in software)

---

## 8. Outliers & Influential Points

### Q25: Difference between outlier and influential point?

**Answer:**
- **Outlier:** Unusual $y$ given $X$ (large residual) → doesn't necessarily change model
- **Influential:** Substantially changes coefficients when removed (high leverage + large residual)

**Key:** All influential points are outliers in some sense, but not all outliers are influential.

**Example:**
- Low leverage, large residual: outlier but not influential (doesn't pull regression line)
- High leverage, large residual: influential (pulls line toward it)
- High leverage, small residual: not influential but affects variance

---

### Q26: How detect and handle influential points?

**Detection:**
1. **Cook's distance:** $D_i > 4/n$ or $D_i > 1$ → investigate
2. **DFFITS:** $|\text{DFFITS}| > 2\sqrt{p/n}$ → influential
3. **DFBETAS:** $|\text{DFBETAS}| > 2/\sqrt{n}$ → influential on that coefficient
4. **Leverage:** $h_{ii} > 2p/n$ → high leverage

**Handling:**
1. **Verify data quality:** Check for errors, measurement issues
2. **Report with/without:** Show sensitivity
3. **Robust regression:** LAD, M-estimators, MM-estimation
4. **Winsorize:** Cap extreme values
5. **Remove only if justified:** Document criteria clearly

---

## 9. Autocorrelation

### Q27: Durbin-Watson test: interpretation and limitations?

**Answer:**
$$DW = \frac{\sum_{i=2}^n (e_i - e_{i-1})^2}{\sum_{i=1}^n e_i^2}$$

**Interpretation:**
- DW ≈ 2: No autocorrelation
- DW < 1.5: Positive autocorrelation
- DW > 2.5: Negative autocorrelation

**Limitations:**
1. Only tests AR(1) autocorrelation
2. Invalid if model includes lagged dependent variable
3. Critical values depend on $n$, $p$ (need tables)
4. Inconclusive region between $d_L$ and $d_U$

**Better:** Use Breusch-Godfrey test (general lags) or check ACF of residuals

---

### Q28: Autocorrelation in time series regression? Solutions?

**Answer:**
**Solutions:**
1. **Add lagged variables:** Include $y_{t-1}$, $x_{t-1}$ as predictors
2. **Cochrane-Orcutt:** Estimate AR(1) error, transform data
3. **Newey-West SEs:** HAC standard errors for valid inference
4. **ARIMA errors:** Model error structure explicitly
5. **VAR/VECM:** For multiple interdependent series
6. **GLS with known correlation structure:** If $\Sigma$ known, use GLS

**Note:** Don't confuse autocorrelation in errors with dynamic relationships (lagged $y$ in model)

---

## 10. Model Selection & Regularization

### Q29: AIC vs BIC: differences and when to use?

**Answer:**
$$\text{AIC} = 2k - 2\ln(\hat{L})$$
$$\text{BIC} = k\ln(n) - 2\ln(\hat{L})$$

**Differences:**
- **Penalty:** AIC = $2k$, BIC = $k\ln(n)$
- **For $n > 7$:** BIC penalty > AIC penalty
- **Goal:** AIC → prediction accuracy, BIC → true model identification

**When to use:**
- **AIC:** Predictive modeling, forecasting, cross-validation alternative
- **BIC:** Explanatory modeling, finding "true" model, larger samples
- **Neither:** Cross-validation generally preferred for prediction

**Properties:**
- AIC not consistent (may overfit as $n \rightarrow \infty$)
- BIC consistent under assumptions (finds true model as $n \rightarrow \infty$)

---

### Q30: When does linear regression fail completely? What are alternatives?

**Answer:**

**1. Severe nonlinearity:**
- Linear model fundamentally wrong
- **Alternatives:** Decision trees, random forests, GAMs, neural networks, splines

**2. High-dimensional ($n < p$):**
- OLS not even defined
- **Alternatives:** Lasso, Ridge, Elastic Net, PCA regression

**3. Complex interactions (many, higher-order):**
- Explosion of terms ($2^p$ interactions)
- **Alternatives:** Tree-based methods, kernel methods, neural networks

**4. Heteroscedasticity + non-normal errors:**
- Inference completely broken
- **Alternatives:** GLMs (Gamma, Poisson), quantile regression, robust regression

**5. Missing at random (MNAR) or not missing at random:**
- OLS biased
- **Alternatives:** Multiple imputation, selection models, pattern mixture models

**6. Causal inference needed:**
- OLS can't handle confounding, selection bias
- **Alternatives:** IV regression, matching, diff-in-diff, RCTs, causal forests

**7. Zero-inflated, count, bounded data:**
- OLS predictions nonsensical (negative counts, >1 probabilities)
- **Alternatives:** Poisson/Negative binomial (counts), logit/probit (binary), Beta (proportions)

**Red flag:** Residuals show systematic patterns that can't be fixed by transformations → need different model class

---

## Bonus: Quick Reference

### When Standardization?
| Scenario | Standardize? |
|----------|-------------|
| Ridge/Lasso | Yes |
| PCA | Yes |
| Comparing coefficients | Yes |
| Original units interpretation | No |
| Categorical dummies | Usually No |

### Diagnostic Flowchart
```
Residual plot curved? → Add polynomial/spline
Residual plot fan? → Robust SE / WLS / Transform y
Q-Q plot off? → Transform y / Bootstrap / Check outliers
DW far from 2? → Add lags / Newey-West
VIF > 10? → Drop / Combine / Ridge
Influential points? → Verify / Robust / Remove
CV error rising? → Simplify model / Regularize
```

### Key Formulas Quick Reference
- $\hat{\beta} = (X^TX)^{-1}X^Ty$
- $\text{MSE} = \frac{1}{n}\sum e_i^2$
- $R^2 = 1 - \frac{\text{SSR}}{\text{SST}}$
- $\bar{R}^2 = 1 - \frac{\text{SSR}/(n-p-1)}{\text{SST}/(n-1)}$
- $\text{AIC} = 2k - 2\ln(\hat{L})$
- $\text{BIC} = k\ln(n) - 2\ln(\hat{L})$
- $\text{Cook's } D_i = \frac{e_i^2}{p\cdot\text{MSE}}\left(\frac{h_{ii}}{(1-h_{ii})^2}\right)$

---

*Last updated: April 2026*
*Questions written for progressive interview assessment (Junior → Staff levels)*