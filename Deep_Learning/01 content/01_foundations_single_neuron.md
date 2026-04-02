# Phase 1 — Foundations: The Single Neuron World

> **Goal:** Understand what a single neuron does, how it learns, and why it's not enough alone.



---

## Topic Structure

```
┌─────────────────────────────────────────────────────────────┐
│  TOPIC 1.x — Topic Name                                     │
│  ─────────────────────────────────────────────────────────  │
│  🧠  Real-World Analogy       → build mental model first    │
│  📖  Concept Deep-Dive        → intuition before math       │
│  🖼️  Diagram            → visual architecture/flow    │
│  ⚠️  Common Misconceptions    → what people get wrong       │
│  📝  Quiz                     → 5–10 MCQs to self-test      │
│  💬  Interview Questions      → with detailed answers       │
│  💻  Code Snippet     → only where it adds insight  │
└─────────────────────────────────────────────────────────────┘
```

---

## Table of Contents

- [1.1 The Perceptron](#11-the-perceptron)
- [1.2 Activation Functions](#12-activation-functions)
- [1.3 Loss Functions](#13-loss-functions)
- [1.4 Gradient Descent](#14-gradient-descent)
- [1.5 Overfitting & Regularization](#15-overfitting--regularization)
- [1.6 Batch, Epoch & Learning Rate Scheduling](#16-batch-epoch--learning-rate-scheduling)

---

<a name="11-the-perceptron"></a>
## 1.1 The Perceptron

### 🧠 Real-World Analogy
Imagine a committee member who votes YES or NO based on weighted evidence. Louder (higher weight) evidence matters more.

### 📖 Concept Deep-Dive

The perceptron is the simplest neural unit — a single neuron that takes inputs, multiplies them by learned weights, sums them up, and passes the result through an activation function to produce an output.

```
     x₁ ──(w₁)──┐
     x₂ ──(w₂)──┼──► [ Σ weights·inputs + bias ] ──► [ Activation ] ──► Output
     x₃ ──(w₃)──┘

Example: Is this email spam?
  x₁ = contains "FREE"   (w₁ = 0.9)
  x₂ = known sender      (w₂ = -0.7)
  x₃ = has link          (w₃ = 0.5)

  Score = 0.9·1 + (-0.7)·0 + 0.5·1 + bias
        = 0.9 + 0 + 0.5 + (-0.3) = 1.1  →  Spam ✓
```

**Key Math:**
```
z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b = Σ(wᵢxᵢ) + b
output = activation(z)
```

### 🖼️ Diagram

```
Perceptron Decision Boundary (2D example):

  x₂
   │    ○ ○ ○     ← Class 0
   │   ○ ○
   │  ─────────── ← Decision boundary (w₁x₁ + w₂x₂ + b = 0)
   │       ● ●
   │        ● ● ● ← Class 1
   └──────────────► x₁

  Points on one side → Class 0
  Points on other side → Class 1
  The line is defined by weights and bias
```

### ⚠️ Common Misconceptions
- **"Perceptron = neuron"** — a perceptron is a specific algorithm with a step function; a neuron is more general and can use any activation
- **"More weights = better"** — without depth, a single perceptron can only learn linearly separable boundaries
- **"The perceptron is outdated"** — it's the building block; logistic regression is essentially a perceptron with sigmoid

### 📝 Quiz (7 MCQs)

1. **What does a bias term do in a perceptron?**
   *(A) Makes weights larger (B) Shifts the decision boundary (C) Normalizes input (D) Prevents overfitting*
   **Answer:** (B) — The bias shifts the decision boundary, allowing non-zero intercept. Without bias, the boundary always passes through the origin.

2. **What fundamental problem can a single perceptron NOT solve?**
   *(A) AND (B) OR (C) XOR (D) NOR*
   **Answer:** (C) — XOR is not linearly separable. A single perceptron can only solve linearly separable problems (AND, OR, NOR are all linearly separable).

3. **What does the weight of an input represent?**
   *(A) The input's value (B) Its importance/influence on output (C) The activation threshold (D) The learning rate*
   **Answer:** (B) — Weights determine how much each input contributes to the final decision. Higher weight = more influential.

4. **The perceptron learning rule updates weights by:**
   *(A) w_new = w_old + lr × (target - output) × input (B) w_new = w_old × gradient (C) Random reset (D) w_new = w_old / lr*
   **Answer:** (A) — The perceptron rule: if prediction is wrong, adjust weights proportional to the error and the input value.

5. **A problem is "linearly separable" when:**
   *(A) The data has many features (B) A straight line/plane can separate the classes (C) The classes overlap (D) There are more than 2 classes*
   **Answer:** (B) — Linear separability means a hyperplane can perfectly divide the classes.

6. **What historical impact did the XOR problem have?**
   *(A) Led to Transformers (B) Caused the "AI Winter" (C) Proved DL works (D) Led to CNNs*
   **Answer:** (B) — Minsky & Papert (1969) showed perceptrons can't solve XOR, which dampened neural network research for years.

7. **Which of these is a linearly separable problem?**
   *(A) XOR (B) XNOR (C) AND (D) Both A and B*
   **Answer:** (C) — AND is linearly separable. XOR and XNOR are not.

### 💬 Interview Questions & Answers

**Q: What is the difference between a perceptron and a logistic regression unit?**
**A:** Both compute a weighted sum of inputs plus bias. The key difference is the activation function and training method. A perceptron uses a step function and the perceptron learning rule (updates on misclassification). Logistic regression uses the sigmoid function and is trained via maximum likelihood / cross-entropy loss with gradient descent. Logistic regression outputs a probability (0-1), while a perceptron outputs a hard 0 or 1.

**Q: Why did the XOR problem matter historically?**
**A:** In 1969, Minsky and Papert proved that a single perceptron cannot learn XOR because it is not linearly separable. This led to widespread pessimism about neural networks, funding dried up, and AI research shifted to symbolic methods — the so-called "AI Winter." The solution (multi-layer networks) was known theoretically but training them was impractical until backpropagation became widely adopted in the 1980s.

**Q: What does it mean for a problem to be "linearly separable"?**
**A:** A problem is linearly separable if there exists a hyperplane (line in 2D, plane in 3D, etc.) that perfectly divides the data points of different classes. AND and OR are linearly separable; XOR is not. This is the fundamental limitation of single-layer perceptrons.

### 💻 Code Snippet

```python
import numpy as np

class Perceptron:
    def __init__(self, n_inputs, lr=0.1):
        self.weights = np.zeros(n_inputs)
        self.bias = 0
        self.lr = lr

    def predict(self, x):
        z = np.dot(self.weights, x) + self.bias
        return 1 if z > 0 else 0  # step function

    def train(self, X, y, epochs=100):
        for _ in range(epochs):
            for xi, yi in zip(X, y):
                pred = self.predict(xi)
                error = yi - pred
                self.weights += self.lr * error * xi
                self.bias += self.lr * error

# XOR — cannot be solved by this perceptron!
X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0, 1, 1, 0])  # XOR
p = Perceptron(2)
p.train(X, y)
print([p.predict(xi) for xi in X])  # Will NOT learn XOR correctly
```

---

<a name="12-activation-functions"></a>
## 1.2 Activation Functions

### 🧠 Real-World Analogy
A dimmer switch (sigmoid) vs. a light switch (step) vs. a valve that blocks negative flow but passes positive (ReLU). Activation functions are the "decision mechanism" of each neuron.

### 📖 Concept Deep-Dive

Without activation functions, a neural network is just a linear regression — no matter how many layers you stack, the output is always a linear function of the input. Activation functions introduce **non-linearity**, which is what allows neural networks to learn complex patterns.

```
Step Function:          Sigmoid:              ReLU:
output                  output                output
  1 ┤    ████████         1 ┤      ╭────         │      ╱
    │                       │    ╭╯               │    ╱
  0 ┤████                 0.5┤───╯              0 ┤───╯
    └──────► input          └──────► input        └──────► input
    (not differentiable)    (vanishes at ends)    (most common today)


GELU (used in Transformers):
  Smooth version of ReLU — slightly negative for small negatives
  Preferred in modern large language models
```

### Comparison Table

| Function     | Range       | Vanishing Gradient? | Use Case           | Formula                    |
|-------------|-------------|---------------------|--------------------|----------------------------|
| Sigmoid     | (0, 1)      | Yes (saturates)     | Output (binary)    | 1 / (1 + e⁻ˣ)            |
| Tanh        | (-1, 1)     | Yes (less so)       | RNNs               | (eˣ - e⁻ˣ)/(eˣ + e⁻ˣ)   |
| ReLU        | [0, ∞)      | No (but dying ReLU) | Hidden layers      | max(0, x)                 |
| Leaky ReLU  | (-∞, ∞)     | No                  | When ReLU dies     | max(0.01x, x)             |
| GELU        | ~(-0.17, ∞) | No                  | Transformers, BERT | x · Φ(x)                  |
| Softmax     | (0, 1), Σ=1 | —                   | Multi-class output | eˣᵢ / Σeˣⱼ               |

### 🖼️ Diagram

```
Vanishing Gradient Problem (Sigmoid):

  gradient
  │
  │  ●  ← at center, gradient = 0.25 (max)
  │ ╱ ╲
  │╱   ╲  ← near ends, gradient ≈ 0
  ┼──────────────► input
  │
  Chain rule: multiply many small numbers
  0.25 × 0.25 × 0.25 × ... (100 times) ≈ 0
  → Early layers get NO learning signal!

Dying ReLU Problem:

  output
  │     ╱
  │   ╱
  0 ─●────────► input
     ↑
     neuron always outputs 0
     gradient = 0 → never learns
     neuron is "dead"
```

### ⚠️ Common Misconceptions
- **"ReLU always works best"** — dying ReLU is a real problem; Leaky ReLU or GELU often better
- **"Softmax is an activation function like ReLU"** — it's a normalization for output layers only, not used in hidden layers
- **"Sigmoid is bad everywhere"** — sigmoid is still the correct choice for binary classification output layers

### 📝 Quiz (8 MCQs)

1. **What problem does ReLU solve that sigmoid doesn't?**
   **Answer:** Vanishing gradient. ReLU has a constant gradient of 1 for positive inputs, while sigmoid's gradient approaches 0 at the extremes.

2. **What is the "dying ReLU" problem?**
   **Answer:** When a neuron's input is always negative, ReLU outputs 0 and the gradient is 0. The neuron can never recover — it's permanently "dead."

3. **Which activation is used in output layers for multi-class classification?**
   **Answer:** Softmax — it converts raw logits to a probability distribution (sums to 1).

4. **Why is sigmoid bad for hidden layers?**
   **Answer:** Sigmoid saturates at 0 and 1, causing gradients to vanish during backpropagation. This prevents deep networks from learning.

5. **What is the range of tanh?**
   *(A) (0, 1) (B) (-1, 1) (C) [0, ∞) (D) (-∞, ∞)*
   **Answer:** (B) — Tanh maps to (-1, 1), which is zero-centered (unlike sigmoid), making optimization easier.

6. **GELU is preferred over ReLU in Transformers because:**
   *(A) It's faster (B) It's smooth and allows small negative values (C) It's linear (D) It has no gradient*
   **Answer:** (B) — GELU is smooth (differentiable everywhere) and doesn't completely block small negatives, which helps in deep architectures.

7. **If all activation functions are removed from a multi-layer network, it becomes:**
   *(A) More powerful (B) Equivalent to a single linear layer (C) A CNN (D) Non-linear*
   **Answer:** (B) — Without non-linearity, stacking linear layers collapses to a single linear transformation.

8. **What does Leaky ReLU add over standard ReLU?**
   *(A) A bias term (B) A small slope for negative inputs (C) A maximum value (D) Softmax normalization*
   **Answer:** (B) — Leaky ReLU uses a small slope (e.g., 0.01) for negative inputs, preventing the dying ReLU problem.

### 💬 Interview Questions & Answers

**Q: Why did sigmoid fall out of favor for hidden layers?**
**A:** Sigmoid saturates — for very large or very small inputs, the output is essentially flat at 0 or 1, and the gradient is nearly zero. During backpropagation, these near-zero gradients are multiplied across layers (chain rule), causing the vanishing gradient problem. This means early layers in deep networks receive almost no learning signal and train extremely slowly or not at all. ReLU solves this because its gradient is exactly 1 for positive inputs.

**Q: Explain the vanishing gradient problem caused by sigmoid.**
**A:** The sigmoid derivative is σ(x)·(1-σ(x)), which has a maximum value of 0.25 (at x=0). During backprop through many layers, gradients are multiplied: 0.25 × 0.25 × ... (N times). For a 10-layer network, the gradient reaching the first layer is at most 0.25¹⁰ ≈ 0.000001. The weights in early layers barely change, so the network can't learn hierarchical features effectively.

**Q: What is GELU and why do Transformers prefer it?**
**A:** GELU (Gaussian Error Linear Unit) is defined as x · Φ(x) where Φ(x) is the cumulative distribution function of the standard normal. Unlike ReLU which has a hard cutoff at 0, GELU smoothly transitions — small negative values still contribute slightly. This smoothness provides better gradient flow and empirically works better in Transformer architectures (BERT, GPT) where deep stacking of attention layers requires stable gradients.

### 💻 Code Snippet

```python
import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def relu(x):
    return np.maximum(0, x)

def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))

x = np.linspace(-5, 5, 100)
# Visualize: plt.plot(x, sigmoid(x), label='sigmoid')
# plt.plot(x, relu(x), label='relu')
# plt.plot(x, gelu(x), label='gelu')
# plt.legend(); plt.show()
```

---

<a name="13-loss-functions"></a>
## 1.3 Loss Functions

### 🧠 Real-World Analogy
Loss is your penalty card in a game. The bigger the mismatch between what you predicted and what was true, the worse your penalty. The entire goal of training is to minimize this penalty.

### 📖 Concept Deep-Dive

A loss function quantifies how wrong the model's predictions are. The choice of loss function defines what the model optimizes for.

```
Regression Task — MSE:
  True:      [3.0,  5.0,  2.0]
  Predicted: [2.5,  4.8,  2.3]
  Errors:    [0.5,  0.2, -0.3]
  Squared:   [0.25, 0.04, 0.09]
  MSE:        mean = 0.127        ← minimize this

Classification Task — Cross-Entropy:
  True label:   Cat (one-hot: [1, 0, 0])
  Predictions:  [0.7, 0.2, 0.1]
  Loss = -log(0.7) = 0.36         ← lower is better
  
  If model was wrong: [0.1, 0.7, 0.2]
  Loss = -log(0.1) = 2.30         ← much higher penalty
```

### 🖼️ Diagram

```
Cross-Entropy Loss Behavior:

  Loss
   │  ╲
   │   ╲
   │    ╲
   │     ╲___________
   │
   └──────────────────► Predicted probability of correct class
   0                   1

  - As predicted prob → 1, loss → 0 (confident AND correct)
  - As predicted prob → 0, loss → ∞ (confident AND wrong = huge penalty)

MSE vs MAE:
  MSE:  penalizes large errors quadratically (sensitive to outliers)
  MAE:  penalizes all errors linearly (robust to outliers)

  Error:    -3    -1    0    1    3
  MSE:       9     1    0    1    9  ← outliers dominate
  MAE:       3     1    0    1    3  ← equal treatment
```

### ⚠️ Common Misconceptions
- **"MSE for classification is fine"** — it penalizes symmetrically and can cause slow convergence with sigmoid outputs
- **"Lower loss always means better model"** — could mean overfitting to training data
- **"Cross-entropy and entropy are the same"** — entropy measures uncertainty of one distribution; cross-entropy measures distance between two

### 📝 Quiz (7 MCQs)

1. **Why do we square errors in MSE?**
   **Answer:** To penalize large errors more heavily and to ensure all errors are positive (negative errors don't cancel positive ones).

2. **What loss function is standard for binary classification?**
   **Answer:** Binary cross-entropy (log loss): -[y·log(p) + (1-y)·log(1-p)]

3. **If a model predicts 0.01 for the correct class, is the loss high or low?**
   **Answer:** Very high — -log(0.01) ≈ 4.6. The model is confidently wrong.

4. **What is Huber loss and when is it preferred?**
   **Answer:** Huber loss combines MSE (for small errors) and MAE (for large errors). It's robust to outliers while being smooth for optimization. Use it when your data has outliers.

5. **For multi-class classification with 10 classes, which loss is standard?**
   *(A) Binary cross-entropy (B) Categorical cross-entropy (C) MSE (D) MAE*
   **Answer:** (B) — Categorical cross-entropy generalizes binary CE to multiple classes.

6. **Cross-entropy loss can be derived from:**
   *(A) Gradient descent (B) Maximum likelihood estimation (C) Random sampling (D) Matrix multiplication*
   **Answer:** (B) — Minimizing cross-entropy is equivalent to maximizing the log-likelihood of the data under the model.

7. **Focal loss addresses what problem?**
   *(A) Slow convergence (B) Class imbalance by down-weighting easy examples (C) Vanishing gradients (D) Overfitting*
   **Answer:** (B) — Focal loss reduces the contribution of well-classified (easy) examples, focusing training on hard examples. Used in object detection (RetinaNet).

### 💬 Interview Questions & Answers

**Q: Why is log-loss (cross-entropy) better than accuracy as a training signal?**
**A:** Accuracy is a discrete metric — a prediction is either right or wrong. It has zero gradient almost everywhere, making it useless for gradient-based optimization. Cross-entropy provides a smooth, differentiable signal that measures not just whether you're right, but *how confident* you are. Moving from 60% confidence to 90% confidence for the correct class is rewarded even though both are "correct."

**Q: What is Huber loss and when would you use it over MSE?**
**A:** Huber loss is defined as: L = 0.5·(y-ŷ)² for |error| ≤ δ, and L = δ·|error| - 0.5·δ² otherwise. It behaves like MSE for small errors (smooth, easy to optimize) and like MAE for large errors (robust to outliers). Use it when your regression data has outliers that would disproportionately influence MSE-based training.

**Q: Explain why cross-entropy loss can be derived from maximum likelihood estimation.**
**A:** For classification, the model outputs probabilities p(y|x). Maximum likelihood seeks to maximize the product of p(yᵢ|xᵢ) across all samples. Taking the log (monotonic, easier to optimize) gives the sum of log p(yᵢ|xᵢ). Minimizing the negative log-likelihood is exactly equivalent to minimizing cross-entropy: -Σ yᵢ·log(pᵢ). This connection shows that cross-entropy isn't arbitrary — it's the principled probabilistic loss for classification.

### 💻 Code Snippet

```python
import numpy as np

def mse_loss(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def binary_cross_entropy(y_true, y_pred):
    eps = 1e-15  # prevent log(0)
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def categorical_cross_entropy(y_true, y_pred):
    eps = 1e-15
    y_pred = np.clip(y_pred, eps, 1)
    return -np.sum(y_true * np.log(y_pred))

# Example
print(mse_loss(3.0, 2.5))                    # 0.25
print(binary_cross_entropy(1, 0.9))           # 0.105 (confident, correct)
print(binary_cross_entropy(1, 0.1))           # 2.303 (confident, wrong!)
```

---

<a name="14-gradient-descent"></a>
## 1.4 Gradient Descent

### 🧠 Real-World Analogy
You're blindfolded in a hilly valley. You feel the slope under your feet and take a small step downhill. Repeat until you stop descending. The learning rate is your step size — too big and you overshoot, too small and you'll be walking forever.

### 📖 Concept Deep-Dive

Gradient descent is the optimization algorithm that powers all of deep learning. It iteratively adjusts weights in the direction that reduces the loss.

```
         Loss
          │    ●  ← start (random weights)
          │   ↓
          │  ●
          │ ↓
          │●           ← step size = learning rate × gradient
          │↓
          │●  ← converged (local/global minimum)
          └────────────────────────► Weights

w_new = w_old - learning_rate × gradient

Learning Rate too HIGH:          Learning Rate too LOW:
  ●                                ●●●●●●●●●●●●●
     ●    ●                                    ●●●
        ●   ← overshoots                          ●●● ← too slow
```

### Variants

| Variant        | Update Uses     | Pros                     | Cons                  |
|---------------|-----------------|--------------------------|-----------------------|
| Batch GD       | Full dataset    | Stable, true gradient    | Slow, memory heavy    |
| Stochastic GD  | 1 sample        | Fast, can escape minima  | Very noisy updates    |
| Mini-batch GD  | Small batch     | Best of both worlds      | Standard choice       |

### 🖼️ Diagram

```
Gradient Descent in 3D Loss Landscape:

         Loss
         ╱│╲
        ╱ │ ╲         Global minimum
       ╱  │  ╲        (rarely found)
      ╱   │   ╲
     ╱ ●→ │    ╲    ← Local minimum
    ╱  ↓  │     ╲     (good enough in practice)
   ╱   ●  │      ╲
  ╱    ↓  │       ╲
 ╱     ●→─┘        ╲__________
╱
└──────────────────────────────► w₁
                                w₂ →

Saddle Point (problematic):
  Curves up in one direction, down in another
  Gradient ≈ 0 but NOT a minimum
  Optimization can stall here
```

### ⚠️ Common Misconceptions
- **"Gradient descent finds the global minimum"** — in practice, it finds a local minimum or saddle point. For overparameterized networks, local minima are usually good enough.
- **"Large learning rate = fast training"** — can diverge entirely, causing NaN losses
- **"SGD is outdated"** — SGD with momentum often generalizes better than Adam for image classification

### 📝 Quiz (8 MCQs)

1. **What does the learning rate control?**
   **Answer:** Step size per weight update. Too high → overshooting/divergence. Too low → slow convergence.

2. **What is the problem with Batch GD on large datasets?**
   **Answer:** Requires computing gradients over the entire dataset for each update — very slow and memory-intensive for large datasets.

3. **Mini-batch GD is a compromise between what two extremes?**
   **Answer:** Batch GD (full dataset, stable but slow) and Stochastic GD (single sample, fast but noisy).

4. **The gradient points in the direction of:**
   *(A) Steepest descent (B) Steepest ascent (C) The minimum (D) Random direction*
   **Answer:** (B) — The gradient points toward steepest ascent. We subtract it to descend.

5. **What is a saddle point?**
   **Answer:** A point where the gradient is zero but it's not a minimum or maximum — it slopes up in one direction and down in another. Optimization can stall here.

6. **Why do we subtract the gradient (not add it)?**
   **Answer:** The gradient points uphill (direction of increase). To minimize loss, we go in the opposite direction: w = w - lr × gradient.

7. **Which variant of GD is most commonly used in practice?**
   *(A) Batch GD (B) Stochastic GD (C) Mini-batch GD (D) Newton's method*
   **Answer:** (C) — Mini-batch GD with batch sizes of 32-256 balances speed and stability.

8. **What happens if the learning rate is too high?**
   **Answer:** The optimizer overshoots the minimum, potentially causing the loss to increase or diverge to infinity (NaN).

### 💬 Interview Questions & Answers

**Q: What is the difference between SGD and Adam?**
**A:** SGD updates weights using only the current gradient (optionally with momentum). Adam (Adaptive Moment Estimation) maintains two running averages per parameter: the first moment (mean of gradients, like momentum) and the second moment (variance of gradients). Each parameter gets its own adaptive learning rate — parameters with large, consistent gradients take smaller steps, while parameters with sparse gradients take larger steps. Adam converges faster but sometimes generalizes worse than SGD with proper tuning.

**Q: What happens if the learning rate is set too high? Too low?**
**A:** Too high: the optimizer overshoots the minimum. The loss oscillates wildly or diverges to infinity. Gradients may explode, producing NaN. Too low: the optimizer converges extremely slowly, gets stuck in poor local minima, and may not reach a good solution within the training budget. There's also a risk of plateauing in flat regions where gradients are tiny.

**Q: Why is mini-batch GD preferred in practice?**
**A:** Batch GD computes exact gradients but is slow and memory-intensive. SGD (single sample) is fast but introduces so much noise that convergence is unstable. Mini-batch GD (typically 32-256 samples) provides: (1) a good approximation of the true gradient, (2) enough noise to escape bad local minima, (3) efficient GPU parallelism (matrix operations on batches), and (4) reasonable memory usage.

### 💻 Code Snippet

```python
import numpy as np

def gradient_descent(X, y, lr=0.01, epochs=100):
    w = np.random.randn(X.shape[1]) * 0.01
    b = 0
    losses = []

    for epoch in range(epochs):
        # Forward pass
        y_pred = X @ w + b
        loss = np.mean((y - y_pred) ** 2)
        losses.append(loss)

        # Compute gradients
        n = len(y)
        dw = -(2/n) * X.T @ (y - y_pred)
        db = -(2/n) * np.sum(y - y_pred)

        # Update weights
        w -= lr * dw
        b -= lr * db

    return w, b, losses

# Example: simple linear regression
X = np.array([[1], [2], [3], [4], [5]], dtype=float)
y = np.array([2.1, 4.0, 5.8, 8.1, 9.9], dtype=float)
w, b, losses = gradient_descent(X, y, lr=0.01, epochs=1000)
print(f"Learned: y = {w[0]:.2f}x + {b:.2f}")
```

---

<a name="15-overfitting--regularization"></a>
## 1.5 Overfitting & Regularization

### 🧠 Real-World Analogy
Memorizing vs. understanding. A student who memorizes past exam questions perfectly (100% on practice tests) fails new questions (60% on real exam). Regularization forces the student to understand patterns, not memorize answers.

### 📖 Concept Deep-Dive

```
Underfitting:              Good Fit:               Overfitting:
    ●   ●                      ●   ●                    ●   ●
  ●       ●                  ● ╰───╯ ●                ●  ╭╮  ●
─────────────────          ─────────────           ──●──╯  ╰──●──
  Model too simple           Generalizes well        Memorized training data

Techniques to prevent overfitting:

  L2 Regularization (Ridge):  add λ·Σw² to loss  →  penalizes large weights
  L1 Regularization (Lasso):  add λ·Σ|w|          →  promotes sparsity
  Dropout:                    randomly zero neurons during training
  Early Stopping:             stop when validation loss increases
  Data Augmentation:          artificially expand training data
  Batch Normalization:        normalizes layer inputs (also a regularizer)
```

### 🖼️ Diagram

```
Dropout Visualized:

Training (Dropout 0.5):          Inference:
  ○──●──○                          ○──○──○
  ●──○──●    (50% zeroed)          ○──○──○   (all active, weights scaled)
  ○──●──○                          ○──○──○

Early Stopping:

  Loss
   │ ╲
   │  ╲  training loss (keeps decreasing)
   │   ╲
   │    ╲___________
   │   ╱╲
   │  ╱  ╲ ← validation loss (starts increasing!)
   │ ╱    ╲
   │╱      ● ← STOP HERE
   └──────────────────► epochs
        ↑
   Best model checkpoint
```

### ⚠️ Common Misconceptions
- **"Overfitting means high accuracy"** — high training accuracy, but poor generalization
- **"More regularization is always better"** — too much leads to underfitting
- **"Dropout is only for large networks"** — useful at any scale where overfitting is observed

### 📝 Quiz (8 MCQs)

1. **What is the key symptom of overfitting?**
   **Answer:** Low training loss, high validation/test loss. The gap between them is the telltale sign.

2. **What does dropout do during training?**
   **Answer:** Randomly sets neuron outputs to zero with probability p (typically 0.2-0.5). This prevents co-adaptation and acts as an ensemble.

3. **L1 regularization tends to produce what kind of weights?**
   **Answer:** Sparse — many weights become exactly zero. This is useful for feature selection.

4. **What is the difference between L1 and L2 regularization?**
   **Answer:** L1 adds |w| to loss (promotes sparsity, feature selection). L2 adds w² to loss (shrinks weights toward zero but rarely exactly zero). L2 is also called "weight decay."

5. **Data augmentation prevents overfitting by:**
   *(A) Adding more layers (B) Artificially expanding training data (C) Reducing model size (D) Increasing learning rate*
   **Answer:** (B) — Transformations like rotation, flipping, cropping create new training examples from existing ones.

6. **What is the bias-variance tradeoff?**
   **Answer:** Bias = error from overly simple model (underfitting). Variance = error from sensitivity to training data (overfitting). Good models balance both — low enough bias to capture patterns, low enough variance to generalize.

7. **How does dropout act as an ensemble method?**
   **Answer:** Each training step uses a different sub-network (random subset of neurons). At inference, all neurons are active with scaled weights, approximating the geometric mean of all possible sub-networks.

8. **When would you use L1 vs. L2 regularization?**
   **Answer:** Use L1 when you want feature selection (sparse weights). Use L2 when you want generally small weights without sparsity. Use both (Elastic Net) for a balance.

### 💬 Interview Questions & Answers

**Q: What is the bias-variance tradeoff?**
**A:** Bias measures systematic error — a high-bias model makes consistent wrong assumptions (underfitting). Variance measures sensitivity to training data — a high-variance model captures noise (overfitting). Total error = bias² + variance + irreducible noise. As model complexity increases, bias decreases but variance increases. The goal is to find the sweet spot where total error is minimized.

**Q: How does dropout act as an ensemble method?**
**A:** Each forward pass with dropout samples a different sub-network (different neurons are active). Training with dropout is equivalent to training 2ⁿ different sub-networks (where n is the number of neurons) with shared weights. At inference, all neurons are active with weights scaled by (1-p), which approximates the geometric mean of all sub-network predictions — similar to model ensembling, but at a fraction of the cost.

**Q: When would you use L1 vs. L2 regularization?**
**A:** L1 (Lasso): use when you suspect many features are irrelevant and want automatic feature selection. L1 drives unimportant weights to exactly zero. L2 (Ridge): use when most features are relevant and you want to prevent any single weight from dominating. L2 shrinks all weights uniformly. Elastic Net (combination of both) is a safe default when you're unsure.

### 💻 Code Snippet

```python
import numpy as np

def l2_regularization(weights, lambda_reg=0.01):
    """Add L2 penalty to loss"""
    return lambda_reg * np.sum(weights ** 2)

def l1_regularization(weights, lambda_reg=0.01):
    """Add L1 penalty to loss"""
    return lambda_reg * np.sum(np.abs(weights))

def dropout(X, p=0.5, training=True):
    """Randomly zero out elements"""
    if not training:
        return X * (1 - p)  # scale at inference
    mask = (np.random.rand(*X.shape) > p).astype(float)
    return X * mask / (1 - p)  # inverted dropout

# Example
weights = np.array([0.5, -0.3, 0.001, 2.0])
print(f"L2 penalty: {l2_regularization(weights):.4f}")  # 0.0509
print(f"L1 penalty: {l1_regularization(weights):.4f}")  # 0.0280
```

---

<a name="16-batch-epoch--learning-rate-scheduling"></a>
## 1.6 Batch, Epoch & Learning Rate Scheduling

### 🧠 Real-World Analogy
Studying for an exam. One epoch = reading the whole textbook once. A batch = one chapter at a time. The learning rate schedule = studying intensely early, then reviewing slowly before the exam.

### 📖 Concept Deep-Dive

```
Dataset size: 10,000 samples
Batch size: 100

  Steps per epoch = 10,000 / 100 = 100 steps
  After 100 steps → 1 epoch complete
  Training for 50 epochs → 5,000 total weight updates

Learning Rate Schedules:
  Step Decay:    lr ×= 0.1 every N epochs     (staircase drop)
  Cosine Decay:  lr follows cosine curve      (smooth, popular)
  Warmup:        lr increases first, then decays (used in Transformers)

  lr
  │\
  │ \
  │  ╰───╮
  │       ╰────────────────────
  └────────────────────────────► epochs
     ↑warmup  ↑decay
```

### 🖼️ Diagram

```
Warmup + Cosine Decay (Transformers):

  lr
   │     ╱╲
   │    ╱  ╲
   │   ╱    ╲
   │  ╱      ╲
   │ ╱        ╲
   │╱          ╲
   └──────────────► steps
   warmup  decay

Step Decay:

  lr
   │████████
   │        ████████
   │               ████████
   │                      ████████
   └──────────────────────────────► epochs
```

### ⚠️ Common Misconceptions
- **"Epoch and iteration are the same"** — iteration = one batch update; epoch = one full pass through data
- **"Learning rate should be constant"** — schedules dramatically improve convergence
- **"Larger batches always help"** — very large batches can hurt generalization (sharp minima)

### 📝 Quiz (7 MCQs)

1. **If dataset = 8,000 samples and batch = 32, how many steps per epoch?**
   **Answer:** 8,000 / 32 = 250 steps.

2. **What is the purpose of learning rate warmup in Transformer training?**
   **Answer:** At the start, weights are random and large gradients can cause instability. Warmup starts with a small lr and gradually increases it, allowing the model to settle into a reasonable region before taking large steps.

3. **What is the difference between an iteration and an epoch?**
   **Answer:** Iteration (step) = one batch update. Epoch = one complete pass through the entire training dataset.

4. **Cosine annealing adjusts the learning rate by:**
   *(A) Linearly decreasing (B) Following a cosine curve (C) Exponential decay (D) Random fluctuation*
   **Answer:** (B) — lr follows a cosine curve from initial to minimum, providing smooth decay.

5. **What effect does batch size have on generalization?**
   **Answer:** Smaller batches introduce gradient noise, which acts as implicit regularization and can lead to flatter minima (better generalization). Very large batches can converge to sharp minima that generalize worse.

6. **How would you tune batch size and learning rate together?**
   **Answer:** Linear scaling rule: if you multiply batch size by k, multiply learning rate by k. This keeps the gradient noise scale consistent. (From "Accurate, Large Minibatch SGD" by Goyal et al.)

7. **What is a learning rate finder?**
   **Answer:** A technique (by Leslie Smith) that starts with a very small lr and exponentially increases it while tracking loss. The optimal lr is where loss decreases fastest. Used in fast.ai and PyTorch Lightning.

### 💬 Interview Questions & Answers

**Q: What is the effect of batch size on generalization?**
**A:** Smaller batch sizes introduce more noise in gradient estimates, which acts as implicit regularization. This noise helps the optimizer escape sharp minima and find flatter regions of the loss landscape, which tend to generalize better. Very large batches reduce noise but can converge to sharp minima that overfit. However, large batches enable better hardware utilization. The practical solution is to use the linear scaling rule (scale lr with batch size) and add explicit regularization.

**Q: Explain cosine annealing with warm restarts.**
**A:** Cosine annealing decreases the learning rate following a cosine curve: lr(t) = lr_min + 0.5*(lr_max - lr_min)*(1 + cos(πt/T)). Warm restarts periodically reset the learning rate back to its maximum, creating cycles. Each cycle allows the optimizer to explore new regions with a high lr before fine-graining with a low lr. This has been shown to help escape local minima and improve final performance.

**Q: How would you tune batch size and learning rate together?**
**A:** Start with a baseline (e.g., batch=32, lr=0.01). If increasing batch size to 128 (4×), scale lr to 0.04 (4×). Validate this rule empirically — it works well up to a point (usually batch ≤ 8k). Beyond that, add warmup and consider LARS/LAMB optimizers. Always monitor validation loss, not just training loss. Use a learning rate finder for initial lr selection.

### 💻 Code Snippet

```python
import numpy as np

def step_decay(lr_initial, epoch, drop=0.5, epochs_drop=10):
    """Reduce lr by factor 'drop' every 'epochs_drop' epochs"""
    return lr_initial * (drop ** (epoch // epochs_drop))

def cosine_annealing(lr_max, lr_min, epoch, T_max):
    """Smooth cosine decay"""
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + np.cos(np.pi * epoch / T_max))

def warmup_lr(step, warmup_steps, lr_peak):
    """Linear warmup"""
    return lr_peak * min(1.0, step / warmup_steps)

# Example: warmup for 1000 steps, then cosine decay
for step in range(10000):
    if step < 1000:
        lr = warmup_lr(step, 1000, 0.001)
    else:
        lr = cosine_annealing(0.001, 0.00001, step - 1000, 9000)
    # use lr for optimizer...
```

---

## Quick Reference: Phase 1 Key Formulas

```
Perceptron:     z = Σ(wᵢxᵢ) + b,  output = activation(z)
Sigmoid:        σ(x) = 1 / (1 + e⁻ˣ)
ReLU:           f(x) = max(0, x)
MSE Loss:       L = (1/n) Σ(yᵢ - ŷᵢ)²
Cross-Entropy:  L = -Σ yᵢ · log(ŷᵢ)
Gradient Desc:  w_new = w_old - lr × ∂L/∂w
L2 Reg:         L_total = L_data + λ·Σwᵢ²
```

---

*Each section follows: Analogy → Concept → Diagram → Misconceptions → Quiz → Interview Answers → Code*
