# Linear Regression – ASCII Diagrams & Visualizations

## Overview
Visual diagnostics are essential for understanding Linear Regression model behavior, detecting assumption violations, and communicating results. This document provides ASCII representations of key regression visualizations.

---

## 1. Least Squares Line Fitting

### Simple Linear Regression (One Predictor)

Data points (•) + Regression line (─) + Residuals (│)

```
    y
    ↑
 60 |                                    •
     |                                 •   │
 50 |                              •        │  ── Regression Line
     |                           •           │  (ŷ = β₀ + β₁x)
 40 |                        •               │  Residual = y - ŷ
     |                     •                  │
 30 |                  •                      │
     |               •    ◄── Residual (eᵢ)   │
 20 |            •                            │
     |         •                              │
 10 |      •                                  │
     |   •                                    │
  0  └───┬───────┬───────┬───────┬───────┬───┴───→ x
      0      10      20      30      40      50
```

### Mathematical Representation
- Each point: $(x_i, y_i)$
- Predicted value: $\hat{y}_i = \hat{\beta}_0 + \hat{\beta}_1 x_i$
- Residual: $e_i = y_i - \hat{y}_i$
- **Least Squares:** Minimizes $\sum e_i^2$ (sum of squared vertical distances)

---

## 2. Residual vs Fitted Plot

### Checking Homoscedasticity & Linearity

#### ✅ Good: Constant Variance (Homoscedasticity)

```
   Residual
    ↑
  50 |                              •
     |                          •     •
  25 |                      •             •
     |                   •                   •
   0 ┼─────────────────────────────────────────→ Fitted
     |                   •                   •
 -25 |                      •             •
     |                          •     •
 -50 |                              •
     └───────┬───────┬───────┬───────┬───────┬───────┐
          10      20      30      40      50      60
                            Fitted Values
```
**Interpretation:** 
- Random scatter around zero
- No pattern → Linearity assumption OK
- Constant spread → Homoscedasticity OK

---

#### ❌ Bad: Heteroscedasticity (Funnel Shape)

```
   Residual
    ↑
 100 |        •                                     •
     |      •     •                              •
  50 |     •          •                       •
     |    •               •                  •
   0 ┼─────────────────────────────────────────────────→ Fitted
     |    •               •                  •
 -50 |     •          •                       •
     |      •     •                              •
-100 |        •                                     •
     └───────┬───────┬───────┬───────┬───────┬───────┐
          10      20      30      40      50      60
                            Fitted Values
```
**Interpretation:**
- Spread increases with fitted values
- Violates homoscedasticity → SEs biased
- **Action:** Transform y, use weighted least squares, or robust SE

---

#### ❌ Bad: Nonlinear Pattern (Model Misspecification)

```
   Residual
    ↑
  50 |    •                        •
     |                              •                         •
   0 ┼─────────────────────────────────────────────────────────→ Fitted
     |                              •                         •
 -50 |    •                        •
     └───────┬───────┬───────┬───────┬───────┬───────┬───────┬───┐
          10      20      30      40      50      60      70   80
                            Fitted Values
```
**Interpretation:**
- U-shaped pattern → Quadratic relationship missed
- **Action:** Add polynomial terms, transform variables, or use nonlinear model

---

## 3. Normal Q-Q Plot (Normality Check)

### ✅ Good: Normal Errors

```
   Theoretical Quantiles
    ↑
  2 |                                                          •
     |                                                      •
  1 |                                                  •
     |                                              •
  0 |─────────────────────────────────────────────────────────→ Sample Quantiles
     |                                              •
 -1 |                                                  •
     |                                                      •
 -2 |                                                          •
     └───────┬───────┬───────┬───────┬───────┬───────┬───────┬───┐
         -2      -1.5     -1      -0.5     0      0.5     1      1.5   2
                              Theoretical Quantiles
```
**Interpretation:**
- Points follow diagonal line → Normality OK
- Deviations in tails → Heavy/light-tailed distribution

---

### ❌ Bad: Non-Normal Errors (Heavy Tails)

```
   Theoretical Quantiles
    ↑
  2 |              •                                   •
     |                                               •
  1 |                                          •
     |                                    •
  0 |─────────────────────────────────────────────────────────→ Sample Quantiles
     |                                    •
 -1 |                                          •
     |                                               •
 -2 |              •                                   •
     └───────┬───────┬───────┬───────┬───────┬───────┬───────┬───┐
         -2      -1.5     -1      -0.5     0      0.5     1      1.5   2
                              Theoretical Quantiles
```
**Interpretation:**
- S-curve shape → Heavy tails (leptokurtic)
- Inverse S-curve → Light tails (platykurtic)
- Curved on one side → Skewed distribution

---

## 4. Leverage Points (Hat Values)

### Identifying High-Leverage Observations

```
    Leverage (hᵢi)
    ↑
    |                                                   •
    |                                                •
 1.0 +                                              •
    |                                            •
    |                                         •
    |                                      •
    |                                   •
    |                                •
    |                             •
    |                          •
    |                       •
    |                    •
    |                 •
    |              •
    |           •
    |        •
    |     •
    |  •
 0.0 └─────────────────────────────────────────────────→ Observation Index
     1    2    3    4    5    6    7    8    9   10   11   12   13

    • = Leverage point (hᵢᵢ > 2p/n or > 3p/n)
    o = Normal observation
```

### Leverage Formula
$$h_{ii} = x_i^T(X^TX)^{-1}x_i$$
where $x_i$ is the $i$-th row of $X$ (including intercept)

**Properties:**
- $0 \leq h_{ii} \leq 1$
- $\sum_{i=1}^n h_{ii} = p$ (number of parameters)
- **Rule of thumb:** High leverage if $h_{ii} > 2p/n$ or $> 3p/n$

---

## 5. Leverage-Residual Plot (Influence Diagnostics)

```
    Standardized Residual
    ↑
     |                            •
     |                 •
     |     •
     |                                          • (High leverage,
     |                              •            large residual)
     |                                           INFLUENTIAL!
   0 ┼─────────────────────────────────────────────────────────→ Leverage
     |                              •
     |            •
     |                         •             ◄── High leverage,
     |     •                              small residual            │
     |                                           Not influential   │
     |                 •                                       │
     |                            •                              │
     │                                                            │
     │ Cook's Distance contours                                  │
     │ (iso-influence lines)                                     │
     │                                                            ↓
     └─────────────────────────────────────────────────────────────────→
     0                     2p/n                          3p/n
                           (Warning)                   (Danger)
                           Threshold                   Threshold
```

### Cook's Distance
$$D_i = \frac{e_i^2}{p \cdot \text{MSE}} \left( \frac{h_{ii}}{(1-h_{ii})^2} \right)$$

**Interpretation:**
- $D_i > 1$ → Potentially highly influential
- $D_i > 4/n$ → Worth investigating
- High leverage + large residual → High influence on coefficients

---

## 6. Partial Regression Plots (Added Variable Plots)

### Purpose
Show relationship between $y$ and $X_j$ after controlling for other predictors

```
    Residuals of y
    on other X's
    ↑
  50 |                            •
     |                         •     •
  25 |                      •           •
     |                   •                 •
   0 ┼─────────────────────────────────────────────────────────→
     |                   •                 •      Residuals of Xⱼ
     |                      •           •           on other X's
 -25 |                         •     •
     |                            •
 -50 | 
     └──────────────┬──────────┬──────────┬──────────┬─────────┐
                  -50       -25        0        25        50
```

### Construction
1. Regress $y$ on all $X$'s except $X_j$ → get residuals $e_{y(-j)}$
2. Regress $X_j$ on all other $X$'s → get residuals $e_{x_j(-j)}$
3. Plot $e_{y(-j)}$ vs $e_{x_j(-j)}$

**Slope =** Coefficient $\hat{\beta}_j$ from full model

**Use:**
- Visualize marginal relationship
- Detect nonlinearity in specific predictor
- Identify influential observations for specific variable

---

## 7. Prediction Interval Fan

### Uncertainty Growth with Extrapolation

```
    y
    ↑
    |                                               
    |                                     •••••••  │ 95% PI
    |                                  •         │ ── Upper bound
    |                               •             │
    |                            •                │
    |                         •                   │
 50 |                      •                      │
    |                   •                         │
    |                •                            │
    |             •                               │
    |          •                                  │
    |       •                                     │
  0 ┼───────┬─────────────────────────────────────┼───────→ x
    |    •  │                                     │
    |  •    │                                     │
    |•      │                                     │
    |  •    │                                     │
-50 |       •                                    │
    |         •                                  │
    |            •                               │
    |               •                            │
    |                  •                         │
    |                     •                      │
 -100|                        •                   │
    |                           •                 │
    |                              •••••••        │ ── Lower bound
    +─────────────────────────────────────────────────────→
     0      10     20     30     40     50     60     70
                     Data range → Extrapolation →
```

### Width Formula
$$\text{Width} \propto \sqrt{1 + x_0^T(X^TX)^{-1}x_0}$$

**Key Features:**
- Narrowest at mean of $x$ (most data)
- Widens as we extrapolate
- Reflects increased uncertainty

---

## 8. R² as Variance Explained

### Total Sum of Squares Decomposition

```
    y
    ↑
    |                                              
    |                                  ┌───────────┐
 80 |                                  │           │
    |                       ┌───────────┤           │
    |                       │           │           │
 60 |                       │           │           │
    |             ┌─────────┤           │           │  (yᵢ - ȳ)²
 40 |             │         │           │           │
    |             │         │           │           │
 20 |  ┌──────────┤         │           │           │
    │  │          │         │           │           │
  0 ┼──┼──────────┼─────────┼───────────┼───────────┼──→
    │  │          │         │           │           │  x
    +──┼──────────┼─────────┼───────────┼───────────┤
  -20|  │          │         │           │           │
    │  │          │         │           │           │
    │  │          │         │      ┌────┴────┐      │
-20 |  │          │         │   ┌──┤    eᵢ²  ├──┐   │
    │  │          │         │   │  │         │  │   │
-40 |  │ (yᵢ-ŷ)²  │ (ŷ-ȳ)² │   │  └──────────┘  │   │
    │  │          │         │                  │   │
-60 |  │          │         │                  │   │
    │  └──────────┴─────────┴──────────────────┘   │
-80 |                                              │
    └──────────────────────────────────────────────┘
```

### Components
- **SST** (Total): $\sum (y_i - \bar{y})^2$ = Total variation
- **SSR** (Residual): $\sum (y_i - \hat{y}_i)^2$ = Unexplained variation
- **SSE** (Explained): $\sum (\hat{y}_i - \bar{y})^2$ = Explained variation

$$SST = SSE + SSR$$
$$R^2 = \frac{SSE}{SST} = 1 - \frac{SSR}{SST}$$

---

## 9. Multiple Regression as Hyperplane

### Two Predictors Case (3D Visualization)

```
                      y
                      ↑
                      │
                      │                              
                      │        •                     
                      │                               
                      │                    •          
                      │                               
                      │        ┌─────────────────────┐
                      │       /                     /│
                      │      /                     / │
                      │     /      Regression     /  │
                      │    /       Plane         /   │
                      │   /                     /    │
                      │  /                     /     │
                      │ /                     /      │
                      │/                     /       │
   ───────────────────┼─────────────────────┼────────┼──→ x₂
                      │/                     /        
                      │/                     /         
                      │/                     /          
                      │/                     /           
                      │/                     /            
                      │/                     /             
                      │/                     /              
                      │/                     /               
                      │/                     /                
                      │/                     /                 
                      │/                     /                  
                      │/                     /                   
                      │/                     /                    
                      │/                     /                     
                      │/                     /                      
                      ↓
                      x₁
```

### Equation
$$\hat{y} = \hat{\beta}_0 + \hat{\beta}_1 x_1 + \hat{\beta}_2 x_2$$

### Geometric Interpretation
- **2D (1 predictor):** Line in $(x, y)$ space
- **3D (2 predictors):** Plane in $(x_1, x_2, y)$ space
- **pD (p predictors):** Hyperplane in $(x_1, ..., x_p, y)$ space

### Distances
- **Vertical distance:** Residual $e_i = y_i - \hat{y}_i$
- **Perpendicular distance:** Mahalanobis distance (accounts for correlation)

---

## 10. Ridge Regression Shrinkage Path

### Coefficient Paths as λ Increases

```
    Coefficient Value
    ↑
  2 |    •
     |     \
     |      \
     |       \
  1 |        •\β₁
     |         \      •
     |          \      \
     |           •\β₂   \
     |            \      \     •
     |             \      \     \
     |              •\β₃    \     \
   0 ┼───────────────\───────\───────\───────→ λ (Regularization)
     |                 \       \      \     \
     |                  •\       \      \     •
     |                    \       •       \     \
-1 |                      \       \        •     \β₄
     |                       \       \                \
     |                        •\       \                 \
     |                          \       •                   \
     |                           \                          \
-2 |                            •\                           •
     └─────────────────────────────────────────────────────────→
     0                          λ₁   λ₂   λ₃              ∞
```

**Properties:**
- All coefficients shrink toward zero
- Some may cross zero (in Lasso)
- Trade-off: Bias ↑, Variance ↓

---

## 11. Cross-Validation Error Curve

### Training vs Validation MSE

```
    Error (MSE)
    ↑
    |                               ⋱
    |                                \
    |                                 \
    |                                  \ Training MSE
    |                                   \
    |                                    \⋱
    |                                     \   
    |                                      ◄─────── Overfitting region
    |                                       \    \
    |                             Min Val    \    \
    |                             MSE        \    \
    |                                │        \    \
    |                                │         \    \⋱
    │                                │          \      \
    │                   Optimal      │           ↘      \ Validation MSE
    │                  Complexity     │             ↘      \
    │                                  │               ⋱   \
    │                                  │                  ↘  \
    │                                  │                     ↘  \
  0 ┼──────────────────────────────────┼───────────────────────────────→ Model Complexity
    │                                  │                           (e.g., polynomial degree)
    │                                  │
    │         Underfitting region      │
    │                                  │
```

**Key Points:**
- **Left:** High bias (underfitting) – both errors high
- **Middle:** Optimal – validation error minimized
- **Right:** High variance (overfitting) – training error ↓, validation error ↑

---

## 12. Residual Distribution Histogram

### Checking Normality Assumption

#### ✅ Normal Distribution

```
    Frequency
    ↑
 200 |                           •
     |                         •   •
     |                       •       •
     |                      •         •
 100 |                    •             •
     |                  •                 •
     |                •                     •
   0 ┼─────────────────────────────────────────────────→ Residuals
     |                •                     •
     |                  •                 •
-100 |                    •             •
     |                      •         •
     |                       •       •
     |                         •   •
-200 |                           •
     └──────────────┬───────┬───────┬───────┬───────┬───────┐
                 -3      -2      -1       0       1       2     3
```

#### ❌ Skewed Distribution

```
    Frequency
    ↑
 200 |       •
     |      • •
     |     •   •
     |    •     •
     |   •       •
 100 |  •         •
     | •           •
     •              •
   0 ┼─────────────────────────────────────────────────→ Residuals
     •              •
     •           •
     •         •
     •       •
-100 | •     •
     |  •  •
     |   ••
     |    •
-200 |
     └──────────────┬───────┬───────┬───────┬───────┬───────┐
                 -3      -2      -1       0       1       2     3
```

**Interpretation:**
- **Symmetric bell:** Normal → OK for inference
- **Right-skewed:** Long tail right → Consider log(y)
- **Left-skewed:** Long tail left → Consider y² or exp(y)
- **Bimodal:** Missing categorical variable or mixture

---

## References

1. **Cleveland (1993):** Visualizing Data – Principles of graphical perception
2. **Cook & Weisberg (1982):** Residuals and Influence in Regression
3. **Anscombe (1973):** Graphs in statistical analysis (famous quartet)

---

*Last updated: April 2026*