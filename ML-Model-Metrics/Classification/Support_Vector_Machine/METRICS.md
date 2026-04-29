# Support Vector Machine (SVM) – Metrics & Evaluation

## Overview
Support Vector Machines are maximum-margin classifiers that find the optimal hyperplane separating classes. Unlike probabilistic models, SVMs require specialized metrics that account for margin geometry, kernel transformations, and support vector influence.

---

## 1. Margin-Based Metrics

### 1.1 Geometric Margin
The functional margin for a sample \((\mathbf{x}_i, y_i)\) is:
\[\hat{\gamma}_i = y_i(\mathbf{w}^T\mathbf{x}_i + b)\]

The geometric margin (normalized) is:
\[\gamma_i = \frac{\hat{\gamma}_i}{\|\mathbf{w}\|}\]

**Interpretation:**
- \(\gamma_i > 0\): Correctly classified
- \(\gamma_i \geq 1\): Correctly classified and outside margin boundary
- \(\gamma_i = 1\): Lies on the margin boundary (support vector)
- \(0 < \gamma_i < 1\): Inside margin but correctly classified
- \(\gamma_i \leq 0\): Misclassified

### 1.2 Margin Distribution Statistics

```python
from sklearn.svm import SVC
import numpy as np

# Train SVM
svm = SVC(kernel='rbf', C=1.0)
svm.fit(X_train, y_train)

# Compute decision function values (signed distance to hyperplane)
decision_values = svm.decision_function(X_test)

# Geometric margin (account for ||w||)
# For non-linear kernels, compute in feature space
w_norm = np.linalg.norm(svm.dual_coef_ @ svm.support_vectors_)
margins = decision_values / w_norm

print(f"Mean margin: {margins.mean():.4f}")
print(f"Min margin: {margins.min():.4f}")
print(f"Margin std: {margins.std():.4f}")
```

**Key Metrics:**
- **Minimum Margin:** Smallest distance to hyperplane. Indicates closest point (often support vector)
- **Mean Margin:** Average confidence across predictions. Larger = more robust classifier
- **Margin Variance:** Consistency of confidence. High variance → unstable decision boundary
- **Hard Margin Ratio:** \(\frac{1}{n}\sum_i \mathbb{I}(\gamma_i \geq 1)\). Fraction of points beyond margin

### 1.3 Margin-to-Noise Ratio
\[\text{MNR} = \frac{\mu_\gamma}{\sigma_\gamma}\]

Ratio of mean margin to margin standard deviation. Higher MNR indicates cleaner separation with consistent confidence.

**Real-World Example:** Credit scoring with 10,000 applicants:
- MNR = 2.5 → Strong, consistent separation between default/non-default
- MNR = 0.8 → Overlapping classes, unreliable predictions

---

## 2. Support Vector Analysis

### 2.1 Support Vector Ratio
\[\text{SVR} = \frac{n_{SV}}{n}\] 

where \(n_{SV}\) = number of support vectors, \(n\) = training samples.

**Interpretation:**
- SVR < 0.05: Efficient model, few critical examples define boundary
- SVR ∈ [0.05, 0.2]: Moderate complexity, reasonable generalization
- SVR > 0.3: Overfitting risk, boundary follows noisy data patterns
- SVR > 0.5: Severe overfitting or highly complex boundary

### 2.2 Support Vector Distribution

```python
import matplotlib.pyplot as plt

# Get support vector indices
sv_indices = svm.support_

# Analyze distribution by class
y_train_sv = y_train[sv_indices]
class_counts = np.bincount(y_train_sv)
print(f"Support vectors per class: {class_counts}")

# Visualize in 2D
plt.scatter(X_train[:, 0], X_train[:, 1], alpha=0.3, label='All samples')
plt.scatter(svm.support_vectors_[:, 0], svm.support_vectors_[:, 1], 
           color='red', s=100, label='Support Vectors')
plt.legend()
plt.show()
```

**Boundary Complexity Indicators:**
- Balanced SV distribution across classes → Healthy separation
- High SV concentration on minority class → Class imbalance effects
- SV clusters near margin → Uncertain boundary regions
- Widespread SV distribution → Complex, non-linear boundary

---

## 3. Hinge Loss

### 3.1 Definition
Hinge loss is the loss function minimized by linear SVMs:
\[\mathcal{L}_{\text{hinge}} = \frac{1}{n} \sum_{i=1}^n \max(0, 1 - y_i(\mathbf{w}^T\mathbf{x}_i + b)) + \frac{\lambda}{2}\|\mathbf{w}\|^2\]

where \(\lambda = \frac{1}{C}\) for regularization parameter \(C\).

### 3.2 Component Analysis

**Classification Loss:**
\[L_{\text{class}} = \max(0, 1 - \hat{\gamma}_i)\]

- Zero when \(\hat{\gamma}_i \geq 1\) (correct, beyond margin)
- Linear in distance when \(0 < \hat{\gamma}_i < 1\) (inside margin)
- Greater than 1 when \(\hat{\gamma}_i \leq 0\) (misclassified)

**Regularization Term:**
\[R = \frac{1}{2}\|\mathbf{w}\|^2\]

Encourages large margins (small \(\|\mathbf{w}\|\)).

### 3.3 Hinge Loss Metrics

```python
from sklearn.metrics import hinge_loss

# Decision function values
decisions = svm.decision_function(X_test)

# Compute hinge loss
h_loss = hinge_loss(y_test, decisions)
print(f"Hinge Loss: {h_loss:.4f}")

# Custom analysis
violations = np.sum(np.maximum(0, 1 - y_test * decisions))
margin_violations = np.sum((y_test * decisions) < 1)

print(f"Total hinge loss: {violations / len(y_test):.4f}")
print(f"Margin violations: {margin_violations} ({100*margin_violations/len(y_test):.1f}%)")
```

**Interpretation:**
- Hinge Loss = 0.0: Perfect classifier with margins ≥ 1
- Hinge Loss < 0.1: Excellent
- Hinge Loss ∈ [0.1, 0.3]: Good
- Hinge Loss > 0.5: Poor separation

---

## 4. ROC-AUC with Kernel Trick

### 4.1 ROC Analysis for SVM

SVMs don't naturally output probabilities, but ROC analysis requires confidence scores. Use decision function values:

```python
from sklearn.metrics import roc_curve, auc, roc_auc_score
import matplotlib.pyplot as plt

# Binary classification
decision_scores = svm.decision_function(X_test)

# Compute ROC curve
fpr, tpr, thresholds = roc_curve(y_test, decision_scores)
roc_auc = auc(fpr, tpr)

print(f"ROC-AUC (Decision Function): {roc_auc:.4f}")

# Plot ROC curve
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, 
         label=f'ROC curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - SVM')
plt.legend()
plt.show()
```

### 4.2 Kernel Impact on ROC-AUC

**Linear Kernel:**
- ROC-AUC measures linear separability
- Good for linearly separable problems
- Fast computation

**Polynomial Kernel:**
- Captures feature interactions
- ROC-AUC improves with degree (to a point)
- Risk: Overfitting → artificially high ROC-AUC on training data

**RBF Kernel:**
```python
# Grid search over gamma
for gamma in [0.01, 0.1, 1.0, 10.0]:
    svm_rbf = SVC(kernel='rbf', gamma=gamma, C=1.0, probability=True)
    svm_rbf.fit(X_train, y_train)
    
    # Decision function ROC-AUC
    scores = svm_rbf.decision_function(X_test)
    auc_decision = roc_auc_score(y_test, scores)
    
    # Probability ROC-AUC (via Platt scaling)
    probs = svm_rbf.predict_proba(X_test)[:, 1]
    auc_prob = roc_auc_score(y_test, probs)
    
    print(f"Gamma={gamma}: AUC_decision={auc_decision:.4f}, AUC_prob={auc_prob:.4f}")
```

**RBF Characteristics:**
- High gamma → complex boundaries → potential overfitting → inflated ROC-AUC
- Low gamma → smoother boundaries → conservative ROC-AUC
- Optimal gamma maximizes validation ROC-AUC, not training

### 4.3 Multi-Class ROC-AUC

```python
from sklearn.preprocessing import label_binarize

# One-vs-Rest ROC-AUC
y_test_bin = label_binarize(y_test, classes=np.unique(y_test))
n_classes = y_test_bin.shape[1]

# Get decision function values
if n_classes == 2:
    scores = svm.decision_function(X_test)
    roc_auc = roc_auc_score(y_test, scores)
else:
    scores = svm.decision_function(X_test)
    roc_auc_ovr = roc_auc_score(y_test_bin, scores, multi_class='ovr')
    roc_auc_ovo = roc_auc_score(y_test_bin, scores, multi_class='ovo')
    
    print(f"ROC-AUC OvR: {roc_auc_ovr:.4f}")
    print(f"ROC-AUC OvO: {roc_auc_ovo:.4f}")
```

---

## 5. Calibration Issues

### 5.1 The Calibration Problem

SVM decision function values are **not** probabilities. They represent signed distances to the hyperplane. Direct use as probabilities leads to systematic errors:

**Typical Biases:**
```python
# Uncalibrated SVM probabilities (via Platt scaling)
y_pred_proba = svm.predict_proba(X_test)[:, 1]

# Check calibration
from sklearn.calibration import calibration_curve

prob_true, prob_pred = calibration_curve(y_test, y_pred_proba, n_bins=10)

print("Calibration Analysis:")
for pt, pp in zip(prob_true, prob_pred):
    print(f"Predicted: {pp:.3f}, Actual: {pt:.3f}, Error: {abs(pt-pp):.3f}")
```

**Common Patterns:**
- Extreme predictions (near 0 or 1) → Overconfident
- Mid-range predictions (near 0.5) → Underconfident
- Sigmoid-shaped miscalibration → Platt scaling works well

### 5.2 Platt Scaling

Platt scaling fits a logistic regression to decision function values:
\[P(y=1|\mathbf{x}) = \frac{1}{1 + \exp(A f(\mathbf{x}) + B)}\]

where \(f(\mathbf{x}) = \mathbf{w}^T\mathbf{x} + b\) is the decision function.

**Implementation:**

```python
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_predict

# Method 1: Built-in Platt scaling (uses 5-fold CV internally)
svm_calibrated = SVC(kernel='rbf', C=1.0, probability=True)
svm_calibrated.fit(X_train, y_train)

# Method 2: Manual calibration with isotonic regression
from sklearn.isotonic import IsotonicRegression

# Get cross-validated decision scores
scores = cross_val_predict(svm, X_train, y_train, cv=5, 
                          method='decision_function')

# Fit isotonic regression
ir = IsotonicRegression(out_of_bounds='clip')
ir.fit(scores, y_train)

# Apply to test data
test_scores = svm.decision_function(X_test)
calibrated_probs = ir.transform(test_scores)
```

### 5.3 Calibration Metrics

**Expected Calibration Error (ECE):**
\[\text{ECE} = \sum_{i=1}^B \frac{n_i}{n} |\text{acc}(b_i) - \text{conf}(b_i)|\]

where \(B\) = bins, \(n_i\) = samples in bin \(i\).

```python
from sklearn.metrics import brier_score_loss
from sklearn.calibration import calibration_curve

# Brier Score (lower = better calibrated)
brier = brier_score_loss(y_test, y_pred_proba)
print(f"Brier Score (uncalibrated): {brier:.4f}")

# ECE calculation
prob_true, prob_pred = calibration_curve(y_test, y_pred_proba, n_bins=10)
bins = np.linspace(0, 1, 11)
bin_counts = np.histogram(y_pred_proba, bins=bins)[0]

errors = []
for i, (true_prob, pred_prob) in enumerate(zip(prob_true, prob_pred)):
    if bin_counts[i] > 0:
        errors.append(bin_counts[i] / len(y_test) * abs(true_prob - pred_prob))

ece = np.sum(errors)
print(f"Expected Calibration Error: {ece:.4f}")
```

**Real-World Impact:**
- Medical diagnosis: Uncalibrated SVM → false confidence in predictions
- Credit risk: Probability of default → requires calibration for threshold setting
- Customer churn: Calibration enables cost-sensitive decisions

---

## 6. Class Imbalance with class_weight

### 6.1 The Imbalance Problem

In imbalanced datasets (e.g., fraud detection: 99% legitimate, 1% fraud), standard SVM ignores the minority class. The margin maximizes overall accuracy, sacrificing rare class detection.

### 6.2 Class Weighting Mechanism

Class weights modify the hinge loss:
\[\mathcal{L} = \sum_{i=1}^n w_{y_i} \max(0, 1 - y_i(\mathbf{w}^T\mathbf{x}_i + b)) + \frac{1}{2}\|\mathbf{w}\|^2\]

where \(w_{y_i} = \frac{n}{k \cdot n_{y_i}}\) for class \(y_i\), \(n\) = total samples, \(n_{y_i}\) = samples in class \(y_i\), \(k\) = number of classes.

### 6.3 Implementing class_weight

```python
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# Simulate imbalanced data
# Class 0: 95%, Class 1: 5%

# Standard SVM (equal weights)
svm_balanced = SVC(kernel='rbf', C=1.0, class_weight=None)
svm_balanced.fit(X_train, y_train)
y_pred_balanced = svm_balanced.predict(X_test)

print("Balanced SVM (no class_weight):")
print(classification_report(y_test, y_pred_balanced))

# Weighted SVM
svm_weighted = SVC(kernel='rbf', C=1.0, class_weight='balanced')
svm_weighted.fit(X_train, y_train)
y_pred_weighted = svm_weighted.predict(X_test)

print("Weighted SVM (class_weight='balanced'):")
print(classification_report(y_test, y_pred_weighted))

# Custom weights
svm_custom = SVC(kernel='rbf', C=1.0, 
                  class_weight={0: 1.0, 1: 10.0})
svm_custom.fit(X_train, y_train)
```

### 6.4 Metrics for Imbalanced Data

**Precision-Recall Trade-off:**

```python
from sklearn.metrics import precision_recall_curve, average_precision_score

y_scores = svm_weighted.decision_function(X_test)
precision, recall, thresholds = precision_recall_curve(y_test, y_scores)
avg_precision = average_precision_score(y_test, y_scores)

print(f"Average Precision Score: {avg_precision:.4f}")

# Compare balanced vs weighted
print("\nBalanced vs Weighted Metrics:")
print(f"Balanced - Precision: {precision_b:.3f}, Recall: {recall_b:.3f}")
print(f"Weighted - Precision: {precision_w:.3f}, Recall: {recall_w:.3f}")
```

**Confusion Matrix Analysis:**

```python
# Balanced
cm_balanced = confusion_matrix(y_test, y_pred_balanced)
print("Balanced Confusion Matrix:")
print(cm_balanced)
# Output: [[TN_bal, FP_bal], [FN_bal, TP_bal]]

# Weighted  
cm_weighted = confusion_matrix(y_test, y_pred_weighted)
print("Weighted Confusion Matrix:")
print(cm_weighted)
# Output: [[TN_w, FP_w], [FN_w, TP_w]]
```

**Key Metrics:**
- **True Positive Rate (Recall):** \(\frac{TP}{TP + FN}\) — Detect rare class
- **False Positive Rate:** \(\frac{FP}{FP + TN}\) — Cost of false alarms
- **Geometric Mean (G-Mean):** \(\sqrt{\text{TPR} \times \text{TNR}}\) — Balance both classes
- **F1-Score:** \(2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}\) — Harmonic mean

### 6.5 Optimal Weight Selection

```python
from sklearn.model_selection import GridSearchCV

# Parameter grid
param_grid = {
    'C': [0.1, 1, 10],
    'class_weight': [{0: 1, 1: w} for w in [1, 5, 10, 20, 50]]
}

svm = SVC(kernel='rbf')
grid_search = GridSearchCV(svm, param_grid, cv=5, 
                           scoring='f1', n_jobs=-1)
grid_search.fit(X_train, y_train)

print(f"Best weights: {grid_search.best_params_}")
print(f"Best F1 score: {grid_search.best_score_:.4f}")
```

---

## 7. Kernel Selection Impact on Metrics

### 7.1 Kernel Types & Metric Sensitivity

| Kernel | Parameters | ROC-AUC Impact | Calibration | Metric Stability |
|--------|-----------|----------------|-------------|------------------|
| Linear | None | Moderate | Good | High |
| Poly | degree, coef0 | Variable | Poor | Medium |
| RBF | gamma | High (with gamma) | Poor | Low |
| Sigmoid | alpha, coef0 | Variable | Poor | Medium |

### 7.2 Kernel-Specific Considerations

**Linear Kernel:**
```python
from sklearn.svm import LinearSVC

# Use LinearSVC for efficiency
linear_svm = LinearSVC(C=1.0, loss='squared_hinge', dual=False)
linear_svm.fit(X_train, y_train)

# Metrics: Consistent, interpretable
# Margin = 1/||w||
decision_vals = linear_svm.decision_function(X_test)
margin = 1.0 / np.linalg.norm(linear_svm.coef_)
print(f"Linear margin: {margin:.4f}")
```

**RBF Kernel (Most Common):**
```python
# gamma = 'scale' (default): 1 / (n_features * X.var())
# gamma = 'auto': 1 / n_features

for gamma_type in ['scale', 'auto', 0.1, 1.0, 10.0]:
    svm_rbf = SVC(kernel='rbf', gamma=gamma_type, C=1.0)
    svm_rbf.fit(X_train, y_train)
    
    # Decision function metrics
    scores = svm_rbf.decision_function(X_test)
    auc = roc_auc_score(y_test, scores)
    
    # Support vector metrics
    sv_ratio = len(svm_rbf.support_) / len(X_train)
    
    print(f"Gamma: {gamma_type:<10} AUC: {auc:.4f}  SV%: {100*sv_ratio:.1f}%")
```

**Polynomial Kernel:**
```python
for degree in [2, 3, 4, 5]:
    svm_poly = SVC(kernel='poly', degree=degree, C=1.0)
    svm_poly.fit(X_train, y_train)
    
    scores = svm_poly.decision_function(X_test)
    auc = roc_auc_score(y_test, scores)
    
    print(f"Degree {degree}: AUC={auc:.4f}")
```

---

## 8. Multi-Class Strategies

### 8.1 One-vs-Rest (OvR) Strategy

Train \(K\) binary classifiers (\(K\) = number of classes):
- Classifier \(k\): Class \(k\) vs all others
- Prediction: \(\hat{y} = \arg\max_k f_k(\mathbf{x})\)

**Implementation:**
```python
from sklearn.multiclass import OneVsRestClassifier

ovr_svm = OneVsRestClassifier(SVC(kernel='rbf', C=1.0, probability=True))
ovr_svm.fit(X_train, y_train)

# Get decision scores for each classifier
scores = ovr_svm.decision_function(X_test)

# Predict probabilities
probs = ovr_svm.predict_proba(X_test)
```

**ROC-AUC for OvR:**
```python
from sklearn.preprocessing import label_binarize

y_test_bin = label_binarize(y_test, classes=[0, 1, 2, 3])
n_classes = y_test_bin.shape[1]

# Compute ROC-AUC for each class
for i in range(n_classes):
    auc_i = roc_auc_score(y_test_bin[:, i], scores[:, i])
    print(f"Class {i} vs Rest: AUC = {auc_i:.4f}")

# Macro-average
roc_auc_ovr = roc_auc_score(y_test_bin, scores, multi_class='ovr')
print(f"Macro ROC-AUC (OvR): {roc_auc_ovr:.4f}")
```

### 8.2 One-vs-One (OvO) Strategy

Train \(K(K-1)/2\) binary classifiers:
- Each pair of classes gets a classifier
- Prediction: Voting (class with most wins)

**Implementation:**
```python
from sklearn.multiclass import OneVsOneClassifier

ovo_svm = OneVsOneClassifier(SVC(kernel='rbf', C=1.0))
ovo_svm.fit(X_train, y_train)

# Number of classifiers
n_classifiers = n_classes * (n_classes - 1) // 2
print(f"OvO classifiers: {n_classifiers}")
```

**ROC-AUC for OvO:**
```python
# OvO doesn't naturally produce per-class scores
# Use decision function from base SVC with multi_class='ovo'

svm_ovo = SVC(kernel='rbf', C=1.0, decision_function_shape='ovo', probability=True)
svm_ovo.fit(X_train, y_train)

# For ROC-AUC, use OvR style analysis
# Or use pairwise ROC-AUC
from sklearn.metrics import pairwise_distances_argmin_min

# Compute pairwise AUCs
for i in range(n_classes):
    for j in range(i+1, n_classes):
        # Get samples from classes i and j
        mask = (y_train == i) | (y_train == j)
        X_pair = X_train[mask]
        y_pair = (y_train[mask] == i).astype(int)
        
        # Train binary classifier
        clf = SVC(kernel='rbf', C=1.0, probability=True)
        clf.fit(X_pair, y_pair)
        
        scores = clf.decision_function(X_pair)
        auc_ij = roc_auc_score(y_pair, scores)
        print(f"Class {i} vs {j}: AUC = {auc_ij:.4f}")
```

### 8.3 OvR vs OvO Comparison

| Aspect | One-vs-Rest (OvR) | One-vs-One (OvO) |
|--------|-------------------|------------------|
| Classifiers | \(K\) | \(K(K-1)/2\) |
| Training Data | All samples (\(n\)) | Subsets (average \(2n/K\)) |
| Prediction Speed | Fast (\(K\) evaluations) | Slower (\(K(K-1)/2\) evaluations) |
| Imbalance Handling | Poor (all vs rest skew) | Better (balanced pairs) |
| ROC-AUC Reliability | Good for macro-average | Better for imbalanced |
| Memory Usage | Lower | Higher |
| Best For | Many classes, balanced data | Fewer classes, imbalanced data |

**Example Comparison:**
```python
import time
from sklearn.metrics import accuracy_score, f1_score

def evaluate_multiclass(X_train, y_train, X_test, y_test, n_classes):
    results = {}
    
    # OvR
    start = time.time()
    ovr = OneVsRestClassifier(SVC(kernel='rbf', C=1.0))
    ovr.fit(X_train, y_train)
    ovr_time = time.time() - start
    
    y_pred_ovr = ovr.predict(X_test)
    
    # Convert y_test to binary for each class
    y_test_bin = label_binarize(y_test, classes=range(n_classes))
    scores_ovr = ovr.decision_function(X_test)
    auc_ovr = roc_auc_score(y_test_bin, scores_ovr, multi_class='ovr')
    
    results['OvR'] = {
        'accuracy': accuracy_score(y_test, y_pred_ovr),
        'f1_macro': f1_score(y_test, y_pred_ovr, average='macro'),
        'auc': auc_ovr,
        'time': ovr_time
    }
    
    # OvO
    start = time.time()
    ovo = OneVsOneClassifier(SVC(kernel='rbf', C=1.0))
    ovo.fit(X_train, y_train)
    ovo_time = time.time() - start
    
    y_pred_ovo = ovo.predict(X_test)
    
    # OvO doesn't naturally give per-class scores for ROC-AUC
    # Use accuracy as proxy
    results['OvO'] = {
        'accuracy': accuracy_score(y_test, y_pred_ovo),
        'f1_macro': f1_score(y_test, y_pred_ovo, average='macro'),
        'time': ovo_time
    }
    
    return results

# Compare
results = evaluate_multiclass(X_train, y_train, X_test, y_test, n_classes=4)
print(f"OvR: Acc={results['OvR']['accuracy']:.3f}, AUC={results['OvR']['auc']:.3f}, Time={results['OvR']['time']:.2f}s")
print(f"OvO: Acc={results['OvO']['accuracy']:.3f}, Time={results['OvO']['time']:.2f}s")
```

---

## Summary of SVM Metrics

| Metric Category | Key Metrics | When to Use | Interpretation |
|----------------|-------------|-------------|----------------|
| **Margin** | Min margin, Mean margin, Margin variance | Model stability assessment | Larger, consistent margins → better generalization |
| **Support Vectors** | SV ratio, SV distribution | Model complexity | Lower ratio → simpler, more robust model |
| **Hinge Loss** | Classification loss, violations | Training quality | Near zero → perfect separation |
| **ROC-AUC** | Binary AUC, OvR AUC, OvO AUC | Imbalanced classification | Higher AUC → better discrimination |
| **Calibration** | ECE, Brier score | Probability-based decisions | Lower error → reliable probabilities |
| **Class Imbalance** | Precision, Recall, F1, G-Mean | Rare class detection | Balance TPR vs FPR based on costs |
| **Kernels** | AUC by γ, SV ratio by kernel | Hyperparameter tuning | Optimize for validation AUC |
| **Multi-Class** | Macro/micro F1, AUC OvR/OvO | Multi-label problems | Choose based on class balance |

**Best Practices:**
1. Always scale features before computing margin-based metrics
2. Use decision function (not probabilities) for ROC-AUC evaluation
3. Calibrate probabilities with Platt scaling or isotonic regression if using thresholds
4. Balance metrics: ROC-AUC + calibration error + margin statistics
5. Monitor support vector ratio for overfitting (aim < 20%)
6. For imbalanced data, use class_weight='balanced' and track precision-recall curves