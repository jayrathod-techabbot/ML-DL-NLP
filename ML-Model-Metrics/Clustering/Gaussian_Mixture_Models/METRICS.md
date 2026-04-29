# Gaussian Mixture Models (GMM) – Metrics & Algorithms

## Overview

A Gaussian Mixture Model is a **generative probabilistic model** that represents the observed data as a mixture of \(K\) multivariate Gaussian distributions. Unlike hard-clustering methods (e.g., K-means), GMM provides **soft assignments**: each point belongs to each cluster with a probability (responsibility), enabling uncertainty quantification and flexible cluster shapes.

## Model Definition

The probability density function for a \(K\)-component GMM is:

\[ p(\mathbf{x}) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k) \]

where:
- \(\pi_k\) is the mixture weight for component \(k\) (\(\pi_k \ge 0\), \(\sum_k \pi_k = 1\))
- \(\mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)\) is the multivariate Gaussian with mean \(\boldsymbol{\mu}_k\) and covariance \(\boldsymbol{\Sigma}_k\)
- \(\boldsymbol{\mu}_k \in \mathbb{R}^d\), \(\boldsymbol{\Sigma}_k \in \mathbb{R}^{d \times d}\) positive definite

## EM Algorithm

GMM parameters \(\theta = \{ \pi_k, \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k \}_{k=1}^K\) are estimated via **Expectation-Maximization (EM)**, an iterative algorithm that monotonically increases the log-likelihood.

### E-step: Compute Responsibilities

The **responsibility** \(\gamma(z_{nk})\) (posterior probability that point \(n\) belongs to component \(k\)) is:

\[ \gamma(z_{nk}) = \frac{\pi_k \, \mathcal{N}(\mathbf{x}_n \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)}{\sum_{j=1}^{K} \pi_j \, \mathcal{N}(\mathbf{x}_n \mid \boldsymbol{\mu}_j, \boldsymbol{\Sigma}_j)} \]

Interpretation: soft assignment of \(\mathbf{x}_n\) to cluster \(k\). Responsibilities satisfy \(\sum_{k=1}^K \gamma(z_{nk}) = 1\) for each \(n\).

### M-step: Update Parameters

Using current responsibilities, update parameters to maximize the expected complete-data log-likelihood:

- **Mixture weights**:
  \[ \pi_k^{\text{new}} = \frac{N_k}{N}, \quad N_k = \sum_{n=1}^N \gamma(z_{nk}) \]

- **Means**:
  \[ \boldsymbol{\mu}_k^{\text{new}} = \frac{1}{N_k} \sum_{n=1}^N \gamma(z_{nk}) \, \mathbf{x}_n \]

- **Covariances**:
  \[ \boldsymbol{\Sigma}_k^{\text{new}} = \frac{1}{N_k} \sum_{n=1}^N \gamma(z_{nk}) \, (\mathbf{x}_n - \boldsymbol{\mu}_k^{\text{new}})(\mathbf{x}_n - \boldsymbol{\mu}_k^{\text{new}})^T \]

Here, \(N\) is the total number of data points. The log-likelihood after each M-step never decreases:

\[ \mathcal{L}(\theta) = \sum_{n=1}^N \log p(\mathbf{x}_n \mid \theta) = \sum_{n=1}^N \log \left( \sum_{k=1}^{K} \pi_k \, \mathcal{N}(\mathbf{x}_n \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k) \right) \]

## Log-Likelihood as Objective

EM maximizes the observed-data log-likelihood. Unlike K-means which minimizes **sum-of-squared Euclidean distances**, GMM maximizes the **probability of the data under the mixture**. This leads to fundamentally different objectives:

- **K-means**: \(\min_{\{C_k\}} \sum_{k=1}^K \sum_{\mathbf{x} \in C_k} \|\mathbf{x} - \boldsymbol{\mu}_k\|^2\) (hard assignments, spherical clusters of equal variance)
- **GMM**: \(\max_{\theta} \sum_{n=1}^N \log \sum_{k=1}^K \pi_k \mathcal{N}(\mathbf{x}_n \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)\) (soft assignments, elliptical clusters with arbitrary covariance)

K-means is a **special case** of GMM with:
- \(\pi_k = 1/K\)
- \(\boldsymbol{\Sigma}_k = \sigma^2 \mathbf{I}\) (spherical, shared variance)
- Taking the limit \(\sigma^2 \to 0\) and using hard assignments (responsibilities become 0/1)

## Covariance Types (Model Flexibility vs. Parameters)

Different covariance structures trade off flexibility against number of parameters and robustness:

1. **Full** (most general):
   - Each component has its own unconstrained covariance \(\boldsymbol{\Sigma}_k\)
   - Ellipses can be arbitrarily oriented and scaled
   - Parameters per component: \(d(d+1)/2\) for covariance + \(d\) for mean = \(d(d+3)/2\)
   - Risk: overfitting with limited data; singular estimates possible

2. **Tied** (shared shape):
   - All components share one covariance: \(\boldsymbol{\Sigma}_k = \boldsymbol{\Sigma}\) for all \(k\)
   - Clusters have same orientation and shape, different locations/weights
   - Parameters: \(d(d+1)/2\) covariance + \(Kd\) means = \(d(d+1)/2 + Kd\)
   - Useful when clusters are similarly shaped but separated

3. **Diagonal** (axis-aligned):
   - \(\boldsymbol{\Sigma}_k = \text{diag}(\sigma_{k1}^2, \dots, \sigma_{kd}^2)\)
   - No correlation between features within a component
   - Parameters per component: \(2d\) (d means + d variances)
   - More robust in high dimensions; faster to compute

4. **Spherical** (K-means-like):
   - \(\boldsymbol{\Sigma}_k = \sigma_k^2 \mathbf{I}\)
   - Isotropic Gaussians; circular/spherical contours
   - Parameters per component: \(d+1\) (mean + single variance)

## Model Selection: BIC and AIC

Selecting the number of components \(K\) and covariance type is critical. Two principled criteria based on likelihood penalize model complexity:

### Akaike Information Criterion (AIC)

\[ \text{AIC} = -2 \, \mathcal{L}(\hat{\theta}) + 2 \, p \]

where \(\mathcal{L}(\hat{\theta})\) is the maximized log-likelihood and \(p\) is the number of free parameters. AIC approximates the expected Kullback–Leibler divergence to the true model and tends to select more complex models.

### Bayesian Information Criterion (BIC)

\[ \text{BIC} = -2 \, \mathcal{L}(\hat{\theta}) + p \, \log N \]

BIC imposes a stronger penalty for sample size \(N\) and is consistent for model selection (as \(N \to \infty\), recovers true \(K\) with probability 1). **BIC often chooses fewer components than AIC**, especially with moderate \(N\).

### Practical Usage

- Fit GMMs for a range of \(K\) (e.g., \(K=1,\dots,K_{\max}\)) and covariance types.
- Compute AIC/BIC for each fit.
- Choose the model with **lowest AIC or BIC**. Plotting criteria vs. \(K\) often reveals an "elbow".
- BIC is preferred when seeking a parsimonious model; AIC when predictive performance matters.
- Validate with domain knowledge and stability checks (e.g., bootstrap).

## Evaluation Metrics

### With Ground-Truth Labels

- **Adjusted Rand Index (ARI)**: Measures similarity between predicted hard assignments (MAP) and true labels, adjusted for chance. Range \[-1, 1\], 1 = perfect match, 0 = random.
- **Normalized Mutual Information (NMI)**: Normalized mutual information between cluster assignments and labels. Range \[0, 1\], higher = better.

Hard assignments for GMM are typically obtained via **maximum a posteriori (MAP)**:
\[ \hat{z}_n = \arg\max_k \gamma(z_{nk}) \]

### Without Labels (Internal Validation)

- **Silhouette Score**: Based on distances, evaluates cohesion/separation of hard assignments. Not directly suited for probabilistic soft clustering; compute on MAP labels.
- **Log-likelihood on held-out data**: Most natural intrinsic metric for GMM. Use cross-validation to estimate generalization.
- **Perplexity**: Exponentiated negative average log-likelihood per point; interpretable as effective number of equally likely predictions.

## Convergence Criteria

EM is iterated until one of the following holds:

1. **Log-likelihood change**:
   \[ |\mathcal{L}^{(t)} - \mathcal{L}^{(t-1)}| < \epsilon_{\text{abs}} \quad \text{or} \quad \frac{|\mathcal{L}^{(t)} - \mathcal{L}^{(t-1)}|}{|\mathcal{L}^{(t-1)}|} < \epsilon_{\text{rel}} \]
   Common thresholds: \(\epsilon_{\text{abs}} = 10^{-3}\) to \(10^{-6}\), relative \(10^{-4}\) to \(10^{-6}\).

2. **Parameter change**:
   \[ \|\boldsymbol{\mu}_k^{(t)} - \boldsymbol{\mu}_k^{(t-1)}\| < \epsilon_\mu, \quad \|\boldsymbol{\Sigma}_k^{(t)} - \boldsymbol{\Sigma}_k^{(t-1)}\| < \epsilon_\Sigma \]

3. **Maximum iterations**: Hard cap (e.g., 100–1000) to prevent infinite loops.

EM converges to a **local maximum** of the likelihood; no guarantee of global optimality.

## Regularization for Covariance Matrices

Singular or near-singular covariances arise when:
- A component has too few points (\(N_k\) small)
- Points are collinear or nearly collinear
- High-dimensional data with \(d \gg N\)

### Common Regularization Techniques

1. **Diagonal loading** (add \(\lambda \mathbf{I}\)):
   \[ \boldsymbol{\Sigma}_k^{\text{reg}} = \boldsymbol{\Sigma}_k + \lambda \mathbf{I} \]
   Ensures positive definiteness; equivalent to a small isotropic prior on covariance. Typical \(\lambda = 10^{-6}\) to \(10^{-3}\) times average eigenvalue of empirical covariance.

2. **Covariance shrinkage** (Ledoit–Wolf style):
   \[ \boldsymbol{\Sigma}_k^{\text{shrunk}} = (1 - \alpha_k) \boldsymbol{\Sigma}_k + \alpha_k \, \text{tr}(\boldsymbol{\Sigma}_k)/d \, \mathbf{I} \]
   Shrinks toward spherical structure; \(\alpha_k \in [0,1]\) controls strength.

3. **Minimum variance floor**:
   Constrain eigenvalues: \(\lambda_{\min}(\boldsymbol{\Sigma}_k) \ge \sigma_{\min}^2 > 0\). Implemented via eigenvalue clipping or adding to diagonal.

4. **Tied or diagonal covariance**: Using simpler covariance types inherently regularizes by reducing parameters.

5. **Bayesian priors** (e.g., Wishart prior on precision):
   MAP estimation with a prior avoids singularities and incorporates domain knowledge.

Regularization is crucial for numerical stability and generalization, especially with limited data or high dimensions.

## Scaling and Preprocessing

- **Feature scaling** (standardization to zero mean, unit variance) is strongly recommended. GMM is not scale-invariant; different units distort distances and covariances.
- **Whitening** (decorrelation + unit variance) can simplify covariance estimation, especially when using full covariances.
- Outliers can disproportionately affect MLE; robust variants (e.g., Student-t mixtures) or outlier trimming may help.

## Summary Checklist

- [ ] Choose covariance type based on data size and shape assumptions.
- [ ] Scale features before fitting.
- [ ] Initialize with multiple random starts or k-means++.
- [ ] Add regularization if covariances become singular.
- [ ] Use BIC/AIC to select \(K\) and covariance type; cross-validate likelihood.
- [ ] Monitor log-likelihood convergence and parameter stability.
- [ ] Evaluate with ARI/NMI (if labels) or held-out likelihood (if not).
