# Support Vector Regression (SVR) - ASCII Diagrams

## ε-Tube Around Regression Function

The ε-insensitive tube defines a margin of tolerance around the regression line:

```
y ^
  |
  |        *  (point outside tube - support vector)
  |       /
  |      / 
  |     /    ---- ε-tube upper boundary ----
  |    /    /
  |   /____/______ regression function f(x) = w·x + b
  |   \    \
  |    \    ---- ε-tube lower boundary ----
  |     \
  |      *  (point outside tube - support vector)
  |       \
  |        *  (point inside tube - NOT support vector)
  |
  +----------------------------------------> x
```

### Zoomed-in Tube View

```
       ε (tube half-width)
       ↑
  ----|----  ← Upper boundary (f(x) + ε)
       |
  -----|----- ← Regression function f(x)
       |
  ----|----  ← Lower boundary (f(x) - ε)
       ↓
```

**Points inside tube:** No penalty, not support vectors
**Points outside tube:** Penalized, become support vectors

## Support Vectors Outside Tube

Visualization of how support vectors are determined:

```
Before SVR fitting:
y ^
  |
  |  *     *  *      *  *
  |    *        *       *
  | *     *  *     *  *
  |    *        *    *
  |
  +--------------------------------> x

After SVR fitting (tube shown):
y ^
  |
  |    *     *  *      *  *    ← Points outside (SVs)
  |   |¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯¯| 
  | *|   *  *     *  *  |*   ← Points inside (NOT SVs)
  |   |    *        *   | 
  |    *     *  *       |    ← Points outside (SVs)
  |    |_______________|
  |
  +--------------------------------> x
       ^^^^^^^^^^^^^^^^
       Support vectors (non-zero α)
```

**Support Vector Count:**
```
Total points: 100
Points inside tube: 70  →  α = 0 (ignore)
Points on/outside tube: 30  →  α ≠ 0 (support vectors)
```

## Linear vs. Kernel Mapping

### Linear SVR (Original Space)

```
y ^
  |
  |     *        
  |        *   
  |   *         *
  |      *   *     ← Data in 2D
  | *        *  
  |   *    *
  |
  +-------------------------> x

Fitted linear function:
y ^
  |
  |     *        
  |        *   
  |---f(x)---*  ← Straight line
  |      *   *     
  | *        *  
  |   *    *
  |
  +-------------------------> x
```

### Kernel SVR (Mapped to Higher Dimension)

```
Original 2D space (non-linear data):
y ^
  |
  |  *   *    
  |    *    *   
  |  *   *   *  ← Parabolic pattern
  |    *    *   
  |  *   *    
  |
  +-------------------------> x

Map to 3D feature space via φ(x) = (x, x²):
z (feature dimension) ^
  |
  |  *   *    
  |    *    *   
  |  *   *   *  ← Now linearly separable in 3D!
  |    *    *   
  |  *   *    
  |
  +-------------------------> (x, x²) plane

Project back to 2D:
y ^
  |
  |  *   *    
  |    *    *   
  |  *   *   *  ← Curved decision boundary
  |    *    *   ← (non-linear in original space)
  |  *   *    
  |
  +-------------------------> x
```

## Different Kernel Function Shapes

### Linear Kernel
```
K(x, y) = x · y

y ^
  |      /
  |     /   ← Straight line
  |    /
  |   /
  |  /
  | /
  +----------------> x
```

### Polynomial Kernel (degree = 2)
```
K(x, y) = (x · y + r)²

y ^
  |      *
  |    *   *
  |   *     *  ← Parabolic curve
  |  *       *
  | *         *
  +----------------> x
```

### Polynomial Kernel (degree = 3)
```
K(x, y) = (x · y + r)³

y ^
  |      *
  |    *   *
  |   *     *  ← Cubic curve (steeper ends)
  |  *       *
  | *         *
  +----------------> x
```

### RBF Kernel (γ = 0.1, broad)
```
K(x, y) = exp(-0.1 * ||x - y||²)

y ^
  |      ****
  |    **    **
  |   *        *  ← Wide, smooth hill
  |  *          *
  | *            *
  +----------------> x
```

### RBF Kernel (γ = 10, narrow)
```
K(x, y) = exp(-10 * ||x - y||²)

y ^
  |        *
  |       * *      ← Narrow, peaked
  |      *   *
  |     *     *
  |    *       *
  +----------------> x
```

## Effect of C Parameter

### Hard Margin (C → ∞)
```
y ^
  |
  |  *    *  *    
  |    *       *  
  |---f(x)--------  ← Fits ALL points (no tube violations allowed)
  |    *      * * 
  |  *     *    *
  |
  +-------------------------> x
Result: Complex, overfitted, all points are support vectors
```

### Moderate C (C = 10)
```
y ^
  |
  |  *    *  *    
  |    *   |   *  
  |---f(x)|------  ← Fits most points, allows some violations
  |    *  | *  * 
  |  *    |*    *
  |       |
  +-------------------------> x
Result: Balanced, some support vectors
```

### Soft Margin (C = 0.1)
```
y ^
  |
  |  *    *  *    
  |    *       *  
  |-------f(x)------  ← Smooth, ignores outliers
  |    *       * * 
  |  *     *    *
  |
  +-------------------------> x
Result: Smooth, few support vectors, may underfit
```

**Summary Table:**
```
C Value    |  Margin  |  Support Vectors  |  Risk
-----------|----------|-------------------|----------
∞ (huge)   |  None    |  All points       |  Overfit
100        |  Narrow  |  Many             |  Overfit
10         |  Medium  |  Moderate         |  Balanced
0.1        |  Wide    |  Few              |  Underfit
0.01       |  Very    |  Very few         |  Underfit
```

## Effect of ε Parameter

### Narrow Tube (ε = 0.01)
```
y ^
  |
  |  |¯¯¯|  ← Very narrow tube
  |  |   |  
  |--|---|--  ← Many points outside = many support vectors
  |  |   |
  |  |___|
  |
  +-------------------------> x
Result: Tight fit, many support vectors
```

### Moderate Tube (ε = 0.1)
```
y ^
  |
  |     |¯¯¯¯|    
  |     |    |  
  |-----|----|--  ← Some points outside = moderate SVs
  |     |    |
  |     |____|
  |
  +-------------------------> x
Result: Balanced fit, moderate support vectors
```

### Wide Tube (ε = 1.0)
```
y ^
  |
  |          |¯¯¯¯¯¯¯|
  |          |       |  
  |----------|-------|--  ← Few points outside = few SVs
  |          |       |
  |          |_______|
  |
  +-------------------------> x
Result: Loose fit, few support vectors
```

**Summary Table:**
```
ε Value  |  Tube Width  |  Support Vectors  |  Fit Quality
---------|--------------|-------------------|-------------
0.001    |  Very narrow |  Almost all       |  Very tight
0.01     |  Narrow      |  Many             |  Tight
0.1      |  Moderate    |  Moderate         |  Good
0.5      |  Wide        |  Few              |  Loose
1.0      |  Very wide   |  Very few         |  Very loose
```

## Regression in High-Dimensional Feature Space

```
Original 1D input: x
           ↓ φ(x) mapping
Feature space: (x, x², x³, ...) or other transformation

1D Input Space:              High-D Feature Space:
y ^                           z ^
  |                             |
  |   *                         |   *
  |     *                       |     *
  |  *    *   ← Non-linear      |  *    *  ← Linear!
  |    *                        |    *
  | *                            | *  
  +--------> x                  +--------> (x, x², x³)
                                     φ(x)

Dot product in feature space:
K(x, y) = φ(x) · φ(y)  ← Computed without explicit φ!

Result in original space:
y ^
  |
  |   *                        
  |     *                      
  |  *    *   ← Curved boundary
  |    *                      
  | *                           
  +--------> x
```

## SVR vs. OLS (Ordinary Least Squares) Comparison

### OLS Linear Regression
```
y ^
  |
  |  *      *     
  |     *       *  
  |  *     *      *  ← Minimizes SQUARED errors
  |     *      *    ← Sensitive to outliers
  |  *      *  *
  |_______/_______  ← Single line fit
  |
  +-------------------------> x

Cost function: Σ (y_i - f(x_i))²
All points affect the line!
```

### SVR with ε-Tube
```
y ^
  |
  |  *      *     
  |     *   |   *  
  |  *  |*     *  |  ← Ignores errors within tube
  |     *  |   *  |  ← Robust to outliers inside tube
  |  *   | *  *  |
  |_____|/|_____|  ← Only points outside tube matter
  |
  +-------------------------> x

Cost function: Σ max(0, |y_i - f(x_i)| - ε) + regularization
Only points OUTSIDE tube affect the fit!
```

### Side-by-Side Comparison

```
                    OLS (Least Squares)        SVR (ε-insensitive)
                    ======================     ====================

Objective:         Minimize squared error      Minimize errors > ε
                   All points matter           Only SVs matter

Outliers:          High influence               Robust (if within ε)

Support:           Uses all data points         Sparse (few SVs)

Complexity:        O(n) or O(n²)               O(n²) to O(n³)

Fit:               Single global line          Local ε-tube

Outlier Example:
y ^
|  *                                    y ^
|    *                                  |    *
|      *                                |      *
|--------L (affected by outlier!)       |------|---- (robust!)
|          *  ← Outlier!                |      | *  ← Outlier ignored
|________________________________> x     |______|_______> x
```

## Complete SVR Optimization Visualization

```
Step 1: Define ε-tube
y ^
|         |¯¯¯¯¯¯|
|         |    |
|---------|----|----  Initial tube
|         |    |
|         |____|
+-> x

Step 2: Find points outside tube (support vectors)
y ^
|     *   |¯¯¯¯¯¯|    *  ← SVs (outside)
|         | *  |    
|---------|----|----  
|       * |    | *  
|     *   |____|    *
+-> x
SVs: 4 points (marked with *)

Step 3: Adjust tube to minimize
        Σ errors_outside + C * ||w||²
y ^
|     *   |¯¯¯¯¯¯|    *  
|         |  * |    
|---------|--|-|----  ← Optimal tube
|       * | *  |    
|     *   |____|    *
+-> x

Prediction: f(x) = Σ α_i * K(x_i, x) + b
(only SVs with α_i ≠ 0 contribute)
```

## Kernel Trick: Implicit High-Dimensional Mapping

```
Explicit mapping (impossible for infinite dims):
φ(x) = (x, x², x³, ...)  ← RBF has infinite dimensional φ!

Instead, compute K(x, y) directly:

Linear: K(x,y) = x·y              ← Dot product in input space
RBF:    K(x,y) = exp(-γ||x-y||²)  ← Dot product in INFINITE space
Poly:   K(x,y) = (x·y + 1)^d      ← Dot product in polynomial space

Result:
          Input Space              Feature Space
          (low-dim)                (high-dim)
              ↓                        ↓
           x,y  →  K(x,y)  =  φ(x)·φ(y)
                        ↑
                   Never compute φ explicitly!
```

## Margin and Support Vectors Summary

```
Classification SVM:              Regression SVR:
+------------------+             +------------------+
|                  |             |    ε-tube:       |
|   *      _       |             |   |¯¯¯¯¯¯¯|      |
|      *  |M|  *   |             |   |  *   |  *   |
|  *  _   |_|  *   |             |---|--|---|------|
|      *  | |  *   |             |   | *    |      |
|   *     |_|      |             |   |______|      |
+------------------+             +------------------+
                |                             |
        Margin = 1/||w||                Tube width = 2ε
        SVs: on margin lines         SVs: outside/ontube
```
