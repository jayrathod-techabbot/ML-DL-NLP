# Ridge & Lasso – Interview Questions (Junior → Staff)

> 30 curated questions with concise, technically accurate answers.  
> Use these to prepare for ML/DS interviews ranging from foundational to advanced.

---

## Foundations & Motivation

**1. Why use regularization in linear regression?**
> Regularization reduces overfitting by adding a penalty on coefficient magnitudes, trading increased bias for reduced variance, improving generalization to unseen data, and stabilizing estimates—especially under multicollinearity or high dimensions.

**2. What is the objective function for Ridge regression?**
> `min_w ||y − Xw||²₂ + λ||w||²₂`  
> Equivalent to OLS constrained to `||w||²₂ ≤ t`. λ ≥ 0 controls strength; λ=0 recovers OLS.

**3. What is the objective function for Lasso regression?**
> `min_w ||y − Xw||²₂ + λ||w||₁`  
> Equivalent to OLS constrained to `||w||₁ ≤ t`. Promotes sparsity (exactly zero coefficients).

**4. Why does Lasso produce sparse solutions while Ridge does not?**
> Geometrically, the L1 constraint region (diamond) has corners on the axes. When the OLS loss contour is tangent near a corner, one or more coefficients are exactly zero. The L2 constraint (circle) has no corners; tangency almost never yields exact zeros.

**5. How does λ affect bias and variance?**
> - λ ↑ → coefficients shrink more → bias ↑, variance ↓  
> - λ ↓ → coefficients approach OLS → bias ↓, variance ↑  
> Optimal λ balances squared bias and variance to minimize total prediction error.

**6. Why is standardization required before applying Ridge/Lasso?**
> The penalty treats all coefficients equally. If features are on different scales, coefficients absorb scale differences, causing unfair shrinkage. Standardizing to mean 0 and variance 1 ensures equal penalization and meaningful λ tuning.

**7. What multicollinearity problems does regularization solve?**
> OLS under multicollinearity has high-variance coefficient estimates and large standard errors. Ridge stabilizes by adding λI to XᵀX, reducing condition number and shrinking correlated-feature coefficients toward each other, lowering prediction variance.

**8. How do Ridge and Lasso differ in handling correlated features?**
> Ridge keeps all correlated features and splits coefficient magnitude among them (similar values). Lasso tends to select one from a correlated group and zero others, leading to instability and potential information loss.

---

## Elastic Net & Extensions

**9. What is the Elastic Net formulation?**
> `min_w ||y − Xw||²₂ + λ₁||w||₁ + λ₂||w||²₂`  
> Often reparameterized as `α||w||₁ + (1−α)||w||²₂` with overall λ. Blends L1 sparsity and L2 grouping/stability.

**10. When should you prefer Elastic Net over pure Lasso or Ridge?**
> - Highly correlated features where entire groups are jointly predictive  
> - p ≫ n (Lasso selects at most n nonzeros; EN can select more)  
> - Want sparsity but more stable selection than Lasso

**11. How do you tune Elastic Net hyperparameters?**
> Grid search over α ∈ [0,1] and λ > 0 using nested cross-validation. Common practice: coarse grid first (α = 0, 0.25, 0.5, 0.75, 1), then refine around best region.

---

## Cross-Validation & Model Selection

**12. How do you choose λ in practice?**
> k-fold cross-validation (typically k=5 or 10) over a logarithmic λ grid. Choose λ minimizing validation MSE or within 1 SE of minimum (one-standard-error rule for simpler model).

**13. Why not use AIC or BIC to choose λ?**
> AIC/BIC assume fixed model dimension and likelihood regularity. Regularized models have effective degrees of freedom < p, complicating criteria. CV directly estimates prediction error and is more reliable.

**14. What is nested cross-validation and why use it?**
> Outer loop estimates generalization performance; inner loop selects λ. Prevents optimistic bias from using the same data for tuning and evaluation. Essential for unbiased performance reporting.

**15. What is the one-standard-error rule?**
> Choose the simplest model (largest λ) whose validation error is within 1 standard error of the minimum. Favors less complex models with comparable performance, improving generalization.

**16. How many folds for CV with small vs. large datasets?**
> Small datasets: use larger k (e.g., 10 or LOOCV) to maximize training data per fold. Large datasets: k=5 is often sufficient and cheaper. Balance bias/variance of CV estimate against compute.

---

## Algorithms & Computation

**17. What is the LARS algorithm and how does it relate to Lasso?**
> Least Angle Regression (LARS) efficiently computes the entire Lasso solution path by incremental, angle-based updates. It produces exact Lasso path for λ decreasing and is faster than solving separately for each λ.

**18. How do you compute Ridge efficiently for many λ values?**
> Compute SVD of X once: X = UDVᵀ. Then solution for each λ is `w(λ) = V D/(D²+λ) Uᵀ y`. Diagonal operations are cheap; avoids refitting for each λ.

**19. What algorithm is commonly used for Lasso/Elastic Net at scale?**
> Cyclic coordinate descent (e.g., glmnet). Updates one coefficient at a time conditionally on others, with warm starts along λ path. Fast, memory-efficient, and numerically stable.

**20. Why use warm starts along the λ path?**
> Solution at λᵢ is close to solution at λᵢ₊₁ (adjacent λ values). Starting optimization from the previous solution accelerates convergence dramatically, especially for path algorithms.

---

## Interpretation & Diagnostics

**21. How do you interpret coefficients after Ridge shrinkage?**
> Coefficients are biased toward zero and cannot be interpreted as in OLS (change in y per unit change in x holding others fixed is attenuated). Focus on prediction performance; for inference, use post-selection inference or debiased Lasso instead.

**22. Does feature importance change after regularization?**
> Yes. Regularization attenuates coefficients non-uniformly: noisy/poorly-determined coefficients shrink more. Relative importance rankings can shift compared to OLS, often stabilizing them under correlation.

**23. How do you assess multicollinearity before regularization?**
> Check correlation matrix, variance inflation factor (VIF), and condition number of XᵀX. VIF > 5–10 or condition number ≫ 30 indicate problematic multicollinearity where Ridge can help.

**24. What does the effective degrees of freedom measure for Ridge?**
> `df(λ) = Σⱼ (dⱼ²/(dⱼ²+λ))` where dⱼ are singular values of X. Measures model complexity; ranges from p (λ=0) to 0 (λ→∞). Used in GCV and model comparison.

---

## High-Dimensional & Edge Cases

**25. What happens when p ≫ n (features ≫ samples)?**
> OLS is underdetermined (infinite solutions). Ridge gives unique solution with many tiny coefficients. Lasso selects at most n nonzeros. EN can select > n when features are grouped. Regularization essential.

**26. Why does Lasso select at most n features (for λ above threshold)?**
> Geometric/optimization argument: with n samples, at most n features can have nonzero coefficients at the optimum for the Lasso problem (follows from KKT conditions and subgradient constraints).

**27. How does adaptive Lasso differ from ordinary Lasso?**
> Adaptive Lasso uses weighted L1 penalty `λ Σ |wⱼ|/|w̃ⱼ|^γ` where w̃ is an initial estimate. Large initial coefficients penalized less, enabling oracle properties (consistent selection + efficient estimation). Two-stage procedure.

**28. When should you use Ridge versus PCA regression?**
> Ridge shrinks all coefficients smoothly and uses all features. PCR rotates to orthogonal components and truncates small-variance directions. Ridge often outperforms PCR when many small effects exist; PCR better when few dominant latent factors drive response.

---

## Strategy & Best Practices

**29. What is your end-to-end tuning strategy for regularized regression?**
> 1. Preprocess: center/scale X and y  
> 2. Define λ grid (e.g., 10^seq(-4,4,length=100)) and α grid if EN  
> 3. Nested CV: inner loop for λ/α selection (k-fold), outer loop for performance  
> 4. Diagnostics: plot λ-path, train/val MSE curves, coefficient trajectories  
> 5. Final model: refit on full training data with best λ/α, report CV metrics and CI  
> 6. Check stability: bootstrap or stability selection if inference/feature selection needed

**30. If Lasso produces very different selected features across CV folds, what would you do?**
> Likely high multicollinearity causing Lasso instability. Actions:  
> - Switch to Elastic Net with α ≈ 0.5 to retain correlated groups  
> - Cluster correlated features and use group representatives or group Lasso  
> - Use Ridge if prediction only (no sparsity needed)  
> - Apply relaxed Lasso (Lasso selection, then Ridge/OLS on selected set)  
> - Consider stability selection for robust feature sets  
> - Report instability as limitation; prioritize domain knowledge