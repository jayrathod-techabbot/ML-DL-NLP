# Support Vector Machine (SVM) – ASCII Diagrams & Visualizations

## Overview
This document presents ASCII-based visualizations of key SVM concepts including maximum margin separators, kernel transformations, soft margins, and ROC curves. These diagrams illustrate the geometric intuition behind SVM classification.

---

## 1. Maximum Margin Separator

### 1.1 Linearly Separable Case

The maximum margin hyperplane is equidistant from the closest points of each class (support vectors).

```
Class +1 Region (Above hyperplane)
═══════════════════════════════════════════════════════ w^T x + b = +1 (Margin Boundary)
                                                         █
    Support Vector ●                                    █
                                                         █
      Margin Gap ████████████████ Decision Boundary: w^T x + b = 0
      (No points) ████████████████ 
                                                         █
            █     Support Vector ●                      █
            █                                         ════════════════════════════════════════ w^T x + b = -1
                                                         █    
Class -1 Region (Below hyperplane)
```

**Key Elements:**
- **Solid dots (●)**: Support vectors — closest points defining the margin
- **Thick lines**: Margin boundaries at \(w^T x + b = \pm 1\)
- **Dashed line**: Decision boundary at \(w^T x + b = 0\)
- **Margin**: Distance between boundaries = \(2/\|w\|\)

### 1.2 Geometric Interpretation

```
                    +1 Class
              +----------------+
              |      ●         |
      w       |       \        |  Decision Boundary
     ↑        |        \       |  w^T x + b = 0
     |        |         ●------+------------------
     |        |               / |
     |        |              /  |       w^T x + b = +1
     |        |        γ=1 /   |       (Margin)
     | Margin |           ●    |       
2/||w|| =     |    γ<1 /      |       w^T x + b = -1
     |        |        /       |       (Margin)
     |        |       /        |       
     |        |      / γ=0     |
     |        |     /          |
     |        |    ●           |
     |        |   Support Vector
     ↓        |
              |
              +----------------+
                    -1 Class

Distance: γ = (w^T x + b) / ||w||
Margin: 2 / ||w||
```

**Arrow w**: Normal vector perpendicular to decision boundary. Larger \(\|w\|\) → narrower margin.

---

## 2. Support Vector Highlighting (2D Example)

### 2.1 Training Data Distribution

```
Training Set (100 points):

Class +1 (●)    Class -1 (○)

      ●                           ●
        ●                       ●
          ●                   ●
            ●               ●
  ██████████     ●       ●     ██████████
  █          █   ●●●     ●●●   █          █  ← Margin boundaries
  █──────────┼───────┼───────┼──────────┬─┤  w^T x + b = 0
  █          █   ○○○     ○○○   █          █  Decision boundary
  ██████████     ○       ○     ██████████
            ○               ○
              ○           ○
                ○       ○
                  ○   ○
                    ○

Legend:
● = Class +1 samples
○ = Class -1 samples
█ = Margin regions (±1)
── = Decision boundary (hyperplane)
Bold ●,○ = Support Vectors (on or inside margin)
```

### 2.2 3D Perspective View

```
                      z
                      ↑
     Class +1         |    
           ●●●         |        ●●●
         ●●●●●         |      ●●●●●
                     w |      ●●●●●●
                       ↓|    ●●●●●●●
 ───────────────────────┼─────────────── Decision Boundary
                       ↑|    ○○○○○○○
      w^T x + b = 0    |      ○○○○○
                       |        ○○○
           ○○○         |          ○
             ○○○       |            ○
               ○○○     |    Class -1
                 ○○○   |
                   ○○○ |
                     ↓ |
                      x-y plane
```

**Insight:** The hyperplane separates the two classes in 3D feature space, maximizing the margin between closest points.

---

## 3. Kernel Transformation: Linear → RBF Space

### 3.1 Original 2D Space (Non-linearly Separable)

```
Class +1 (●)     Class -1 (○)

      ○ ○                           ○ ○
     ○   ○                         ○   ○
    ○     ○                       ○     ○
   ○       ○                     ○       ○
  ○         ○         ═══════════━╪═══════════  Linear separator?
   ○       ○         \           / ○       ○    Cannot separate!
    ○     ○           \         /   ○     ○
      ○   ○             ● ● ● ●     ○   ○
        ○ ○               ● ●         ○ ○
                          ● ●   
                              ●

Linear boundary (──) fails to separate classes
```

### 3.2 RBF Kernel Transformation to Higher Dimension

The RBF kernel implicitly maps points to infinite-dimensional space:
\[K(\mathbf{x}, \mathbf{y}) = \exp(-\gamma \|\mathbf{x} - \mathbf{y}\|^2)\]

```
After RBF transformation (3D visualization):

                            z (transformed dimension)
                            ↑
                  Class +1  |
                   ● ● ●    |
                  ●   ●     |        ● ● ● ●
                 ●    ●     |      ●       ●
                ●     ●     |     ●         ●
         ════════╪══════════╪═══════╪═══════════ Decision boundary (plane)
               ●   |         |       ●
                  ●●●       |      ●●●
                 ○○○       |     ○○○
                     ○○○    |    ○○○
                         ○○○|   ○○○
                           ○○○○
                             ↓
                  Class -1   |
                            |
                      x-y feature space
```

**Key Insight:** RBF kernel creates "hill" around each support vector, lifting points into higher dimensions where they become linearly separable.

### 3.3 Kernel Trick Visualization

```
Low-dimensional space (input):          High-dimensional space (feature):

    ○      ●                              z = ϕ(x)
     \    /                                 
      \  /                                  ●●●●●
       \/                                   |     |
        X                                    \   /
       / \                                    \ /
      /   \                                    X
     /  ●  \                                 /   \
    ○       ○                              /       \
                                          ●           ●
                                         /             \
                                        /               ○○
                                       ○
```

The kernel function computes dot products in high-D without explicitly computing \(\phi(\mathbf{x})\):
\[K(\mathbf{x}_i, \mathbf{x}_j) = \langle \phi(\mathbf{x}_i), \phi(\mathbf{x}_j) \rangle\]

---

## 4. Decision Boundaries in Different Kernels

### 4.1 Linear Kernel

```
Decision boundary: straight line (2D) / hyperplane (n-D)

      ●           ●                     ●
        ●                               ●
          ●           ──────────────────●───── Decision boundary
            ●       /                 ●
              ●   /                   ●
                ●                     ●
              /   ○                 ○
            /       ○             ○
          /           ○         ○
        /               ○     ○
      /                   ○ ○
    ○                     ○
    ○

Equation: f(x) = w^T x + b = 0
Characteristics: Flat, no curvature, limited flexibility
```

### 4.2 Polynomial Kernel (degree=3)

```
Decision boundary: curved polynomial surface

      ●                                   ●
        ●                               ●
                     ═════════════════════━━━━═══
                   ║ ║                    ║ ║
                   ║ ║                    ║ ║
                 ╔═════╪═════╗          ╔═════╪═════╗
                 ║     │     ║          ║     │     ║
                 ║     │     ║          ║     │     ║
    Decision    ║  ●  │     ║    ●     ║     │  ●  ║
    boundary    ║     │     ║          ║     │     ║
                 ║     └─────┼─────────┘     │     ║
                 ║           │               │     ║
                 ║           ●               │     ║
                 ║         ╱ ╲╱              │     ║
                 ║        ╱    ╲             │     ║
                 ║       ╱      ╲            │     ║
                 ║      ╱        ╲           ●     ║
                 ║     ╱          ╲          ║     ║
                 ╚═════╪═══════════╪══════════╪═════╝
                       ╱            ╲        ╱      
                      ╱              ╲      ╱       
                     ╱               ╲    ╱        
                    ╱                 ●  ╱         
                   ╱                   ╱            
                  ╱                   ╱             
                ╱                   ╱               
               ○                   ○               

Equation: f(x) = (γx^T x' + r)^d
Characteristics: Curved, captures polynomial interactions
```

### 4.3 RBF Kernel (Gaussian)

```
Decision boundary: smooth, flexible, can create islands

      ●                                      ●
       ●                                   ●
         ●                               ●
           ●                           ●
             ════════════════════════════════════
           ╱ ╲                               ╱ ╲
         ╱     ╲                           ╱     ╲
       ╱         ╲  ●                  ●  ╱         ╲
     ╱    ═══════╪═══════ Decision ════╪═════════════╯
   ╱           ╭─┴─╮                   ╱
 ╱           ╭─┴─╮ ├─╮                 ╱
 ╲    ═══════╮   ╰─┘ ╰════════════════╯
   ╲         │ ●                      ╱
     ╲      ╱  ╲                     ╱
       ╲  ╱      ╲                 ╱
         ╲        ╲               ╱
           ╲        ╲           ╱
             ╲        ╲         ╱
               ╲        ╲       ╱
                 ╲        ╲   ╱
         ●         ╲        ╲ ╱
                     ╲        ╲╱
                       ╲        ╲
                         ╲        ╲
                           ╲        ╲
                            ○         ╲
                             ○          ╲
                               ○          ╲
                                 ○           ╲

Equation: f(x) = exp(-γ||x - x'||^2)
Characteristics: Smooth, local decisions, can create complex shapes
```

### 4.4 Sigmoid Kernel

```
Decision boundary: S-shaped (neural network-like)

      ●                                  ●
        ●                              ●
          ●                          ●
            ●                     ●
              ●                ════════════════
                ●             ╱
                  ●        ╱
                    ●═════╯
                       ╱ ╲
                     ╱     ╲
                   ╱         ╲
                 ╱             ╲
               ╱                 ╲
             ╱                     ╲
           ╱         ●               ╲
         ╱                             ╲
       ╱           ○                   ╲
     ╱                                    ╲
   ╱                                        ╲
 ╱                                            ╲
╱                                              ╲
                                                 ╲
                                                   ╲
                                                     ╲
                                                       ○
                                                         ○
                                                           ○

Equation: f(x) = tanh(γx^T x' + r)
Characteristics: Neural network activation-like boundary
```

---

## 5. Soft Margin with Slack Variables

### 5.1 Hard Margin vs Soft Margin

**Hard Margin (C = ∞):** No misclassifications allowed

```
      ●           ●                       ●
        ●       ●                           ●
          ●   ●                               ●
            ┌───────────────────────────────────┐
            │   │                               │
            │   │      MARGIN (no violations)   │
            │   │                               │
            └───┼───────────────────────────────┤
                │                               │
                │                               │
                │                               │
      ○       ○                                 ○
        ○   ○                                   ○
          ○                                       ○

Strict: All points outside margin, no misclassifications
```

**Soft Margin (C finite):** Allows violations

```
      ●           ●                       ●
        ●      \\                             ●
          ●      ╲  ● ξ=0.5                ●
            ══════╪════════════════════════╪═══ Decision boundary
                   ╲  │                   ╲
                     ╲│ ξ=1.2             ╲
              ○       ╲│                  ╲
                       ╲│       ○         ╲
                        ╲│    ○           ╲
                         ╲│○               ╲
                          ╲│                ╲
     Misclassified ○--------╯                 ╲
                          ╲                     ╲
                           ╲        ○           ╲
                            ╲                     ╲
                             ╲       ○            ╲
                              ╲                     ╲
                               ╲       ○            ╲
                                ╲                     ╲
                                 ○                     ○

ξ (xi) = Slack variable: distance of violation
- ξ = 0: Point correctly classified, outside margin
- 0 < ξ < 1: Point inside margin but correct side
- ξ ≥ 1: Point misclassified
```

### 5.2 Slack Variable Magnitudes

```
Severity of violations:

      ●                                       ●
        ●                                   ●
          ●     ξ=0.1 (inside margin)      ●
            ════════════════════════════════════
           ╱ │╲                              ╱
         ╱   │  ╲╲                          ╱
       ╱     │    ╲  ╲                    ╱
     ╱       │      ╲    ╲       ξ=0.8   ╱
   ╱         │        ╲      ╲        ╱
 ╱   ●      │         ╲        ╲    ╱
             │          \  ●    ╲  ╱
             │           ╲       ╱╱
             │            \     ╱
             │             ╲   ╱
             │   ξ=1.3      ╲ ╱
      ○─────┼═══════════════╯╱══════════════ Decision boundary
             │                ╲
             │                 ╲ ╲
             │                  ╲   ╲
             │            ○       ╲     ╲
             │                       ╲       ╲
             │                        ╲         ╲
             │                ○         ╲         ╲
             │                             ╲           ╲
             │                              ╲    ○      ╲
             │                               ╲             ╲
             │                                ╲              ╲
             │                   ○            ╲              ╲
             │                                 ╲               ╲
             │                                  ╲                ╲
             │                                   ╲                 ╲
             │                                    ╲                  ╲
             │                                     ╲                   ╲
             │                                      ╲                    ╲
             │                                       ╲                     ╲
             │                                        ╲                      ╲
             │                                         ╲                       ╲
             │                                          ╲                        ╲
             │                                           ╲                         ╲
             │                                            ╲                          ╲
             │                                             ╲                           ╲
             │                                              ╲                            ╲
             │                                               ╲                             ╲
             │                                                ╲                              ╲
             │                                                 ╲                               ╲
             │                                                  ╲                                ╲
             │                                                   ╲                                 ╲
             │                                                    ╲                                  ╲
             │                                                     ╲                                   ╲
             │                                                      ╲                                    ╲
             │                                                       ╲                                     ╲
             │                                                        ╲                                      ╲
             │                                                         ╲                                       ╲
             │                                                          ╲                                        ╲
             │                                                           ╲                                         ╲
             │                                                            ╲                                          ╲
             │                                                             ╲                                           ╲
             │                                                              ╲                                            ╲
             │                                                               ╲                                             ╲
             │                                                                ╲                                              ╲
             │                                                                 ╲                                               ╲
             │                                                                  ╲                                                ╲
             │                                                                   ╲                                                 ╲
             │                                                                    ╲                                                  ╲
             │                                                                     ╲                                                   ╲
             │                                                                      ╲                                                    ╲
             │                                                                       ╲                                                     ╲
             │                                                                        ╲                                                      ╲
             │                                                                         ╲                                                       ╲
             │                                                                          ╲                                                        ╲
             │                                                                           ╲                                                         ╲
             │                                                                            ╲                                                          ╲
             │                                                                             ╲                                                           ╲
             │                                                                              ╲                                                            ╲
             │                                                                               ╲                                                             ╲
             │                                                                                ╲                                                              ╲
             │                                                                                 ╲                                                               ╲
             │                                                                                  ╲                                                                ╲
             │                                                                                   ╲                                                                 ╲
             │                                                                                    ╲                                                                  ╲
             │                                                                                     ╲                                                                   ╲
             │                                                                                      ╲                                                                    ╲
             │                                                                                       ╲                                                                     ╲
             │                                                                                        ╲                                                                      ╲
             │                                                                                         ╲                                                                       ╲
             │                                                                                          ╲                                                                        ╲
             │                                                                                           ╲                                                                         ╲
             │                                                                                            ╲                                                                          ╲
             │                                                                                             ╲                                                                           ╲
             │                                                                                              ╲                                                                            ╲
             │                                                                                               ╲                                                                             ╲
             │                                                                                                ╲                                                                              ╲
             │                                                                                                 ╲                                                                               ╲
             │                                                                                                  ╲                                                                                ╲
             │                                                                                                   ╲                                                                                 ╲
             │                                                                                                    ╲                                                                                  ╲
             │                                                                                                     ╲                                                                                   ╲
             │                                                                                                      ╲                                                                                    ╲
             │                                                                                                       ╲                                                                                     ╲
             │                                                                                                        ╲                                                                                      ╲
             │                                                                                                         ╲                                                                                       ╲
             │                                                                                                          ╲                                                                                        ╲
             │                                                                                                           ╲                                                                                         ╲
             │                                                                                                            ╲                                                                                          ╲
             │                                                                                                             ╲                                                                                           ╲
             │                                                                                                              ╲                                                                                            ╲
             │                                                                                                               ╲                                                                                             ╲
             │                                                                                                                ╲                                                                                              ╲
             │                                                                                                                 ╲                                                                                               ╲
             │                                                                                                                  ╲                                                                                                ╲
             │                                                                                                                   ╲                                                                                                 ╲
             │                                                                                                                    ╲                                                                                                  ╲
             │                                                                                                                     ╲                                                                                                   ╲
             │                                                                                                                      ╲                                                                                                    ╲
             │                                                                                                                       ╲                                                                                                     ╲
             │                                                                                                                        ╲                                                                                                      ╲
             │                                                                                                                         ╲                                                                                                       ╲
             │                                                                                                                          ╲                                                                                                        ╲
             │                                                                                                                           ╲                                                                                                         ╲
             │                                                                                                                            ╲                                                                                                          ╲
             │                                                                                                                             ╲                                                                                                           ╲
             │                                                                                                                              ╲                                                                                                            ╲
             │                                                                                                                               ╲                                                                                                             ╲
```