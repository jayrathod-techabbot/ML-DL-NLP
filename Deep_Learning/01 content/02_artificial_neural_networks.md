# Phase 2 — Artificial Neural Networks (ANN)

> **Goal:** Understand how stacked neurons form a network, how it learns, and how to keep it from memorizing.



---

## Topic Structure

```
┌─────────────────────────────────────────────────────────────┐
│  TOPIC 2.x — Topic Name                                     │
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

- [2.1 Anatomy of an ANN](#21-anatomy-of-an-ann)
- [2.2 Forward Propagation](#22-forward-propagation)
- [2.3 Backpropagation](#23-backpropagation)
- [2.4 Optimizers](#24-optimizers)
- [2.5 Overfitting & Regularization](#25-overfitting--regularization)
- [2.6 Batch, Epoch & Learning Rate Scheduling](#26-batch-epoch--learning-rate-scheduling)

---

<a name="21-anatomy-of-an-ann"></a>
## 2.1 Anatomy of an ANN

### 🧠 Real-World Analogy
An assembly line. Raw material (input) passes through multiple workstations (layers), each adding transformation, until a final product (prediction) emerges.

### 📖 Concept Deep-Dive

An Artificial Neural Network (ANN), also called a Multi-Layer Perceptron (MLP), consists of layers of neurons stacked together. Each layer transforms the input through learned weights and non-linear activations.

```
Input Layer    Hidden Layer 1    Hidden Layer 2    Output Layer
   (3)              (4)               (4)              (2)

   x₁ ──────►  ○  ○  ○  ○  ──►  ○  ○  ○  ○  ──►  ○  ○
   x₂ ──────►  ○  ○  ○  ○  ──►  ○  ○  ○  ○  ──►  ○  ○
   x₃ ──────►  ○  ○  ○  ○  ──►  ○  ○  ○  ○

          Weights connect every neuron to every neuron in next layer
          = "Fully Connected" or "Dense" layer
```

**Key Terms:**
- **Depth**: number of hidden layers — makes it "deep"
- **Width**: number of neurons per layer
- **Parameters**: total count of weights + biases (what gets trained)
- **Capacity**: how complex a function the network can represent

### 🖼️ Diagram

```
Parameter Count Example:
  Input: 784 (28×28 image)
  Hidden 1: 512 neurons
  Hidden 2: 256 neurons
  Output: 10 classes

  Layer 1 weights: 784 × 512 = 401,408
  Layer 1 biases:  512
  Layer 2 weights: 512 × 256 = 131,072
  Layer 2 biases:  256
  Output weights:  256 × 10  = 2,560
  Output biases:   10
  ─────────────────────────────────
  Total parameters: 535,818

Universal Approximation Theorem:
  A network with ONE hidden layer (and enough neurons)
  can approximate ANY continuous function.
  But: "enough neurons" might be exponentially many.
  Depth is more efficient than extreme width.
```

### ⚠️ Common Misconceptions
- **"Deeper always = better"** — diminishing returns + vanishing gradients make very deep plain networks hard to train
- **"More neurons = smarter"** — without the right architecture and training, it's just slower
- **"ANNs can learn anything"** — they need appropriate architecture, sufficient data, and proper training

### 📝 Quiz (8 MCQs)

1. **What is the difference between depth and width in a neural network?**
   **Answer:** Depth = number of hidden layers (how deep). Width = number of neurons per layer (how wide).

2. **What are the learnable components of a neural network?**
   **Answer:** Weights (connections between neurons) and biases (per-neuron offsets).

3. **Why is a network called "fully connected"?**
   **Answer:** Every neuron in one layer connects to every neuron in the next layer — no connections are skipped.

4. **The Universal Approximation Theorem guarantees:**
   *(A) Any network learns perfectly (B) A single hidden layer can approximate any continuous function (C) Depth is always better (D) Training always converges*
   **Answer:** (B) — With enough neurons, a single hidden layer can approximate any continuous function to arbitrary precision.

5. **What is a hyperparameter vs. a parameter?**
   **Answer:** Parameters are learned (weights, biases). Hyperparameters are set by the engineer (learning rate, number of layers, batch size, etc.).

6. **How do you choose the number of hidden layers?**
   **Answer:** Start simple (1-2 layers), increase until validation performance plateaus. Use cross-validation. Modern practice: use architectures proven for your task type.

7. **A network with 784 inputs, 512 hidden, 10 outputs has how many parameters (approximately)?**
   **Answer:** (784×512 + 512) + (512×10 + 10) = 401,920 + 5,130 = 407,050

8. **What determines a network's "capacity"?**
   **Answer:** The number and arrangement of parameters. More parameters = higher capacity = can represent more complex functions.

### 💬 Interview Questions & Answers

**Q: What is the Universal Approximation Theorem and what does it guarantee?**
**A:** The theorem states that a feedforward network with a single hidden layer containing a finite number of neurons (with appropriate activation) can approximate any continuous function on compact subsets of ℝⁿ to arbitrary accuracy. Key caveats: (1) the number of neurons may need to be exponentially large, (2) it says nothing about learnability — just representability, (3) depth can represent the same functions with far fewer parameters. This is why deep networks are preferred over wide shallow ones.

**Q: How do you choose the number of hidden layers for a problem?**
**A:** There's no universal formula. Practical approach: start with 1-2 hidden layers (sufficient for many problems). Add layers if the problem has hierarchical structure (like images or language). Monitor validation loss — if adding layers doesn't improve it, the model is deep enough. Modern practice uses architectures validated on benchmarks (ResNet for images, Transformers for text) rather than designing from scratch.

**Q: What is the difference between parameters and hyperparameters?**
**A:** Parameters are the internal variables learned during training — weights and biases. They're adjusted by backpropagation to minimize loss. Hyperparameters are external settings chosen before training — learning rate, number of layers, neurons per layer, batch size, regularization strength, etc. They control the training process and model architecture. Hyperparameters are typically tuned via grid search, random search, or Bayesian optimization.

### 💻 Code Snippet

```python
import numpy as np

class DenseLayer:
    def __init__(self, n_inputs, n_neurons):
        self.weights = 0.01 * np.random.randn(n_inputs, n_neurons)
        self.biases = np.zeros((1, n_neurons))

    def forward(self, inputs):
        self.output = np.dot(inputs, self.weights) + self.biases
        return self.output

# Build a 3-layer network
layer1 = DenseLayer(784, 512)   # input → hidden1
layer2 = DenseLayer(512, 256)   # hidden1 → hidden2
layer3 = DenseLayer(256, 10)    # hidden2 → output

# Parameter count
total = sum(l.weights.size + l.biases.size
            for l in [layer1, layer2, layer3])
print(f"Total parameters: {total:,}")  # 535,818
```

---

<a name="22-forward-propagation"></a>
## 2.2 Forward Propagation

### 🧠 Real-World Analogy
A telephone chain. The message (input) is passed along, each person (neuron) transforms it slightly, until it reaches the last person (output). Each person adds their own interpretation (weights + activation).

### 📖 Concept Deep-Dive

Forward propagation is the process of computing the output of a neural network given an input. Data flows from input to output, layer by layer.

```
For each layer:

  z = W · x + b          (linear transformation)
  a = activation(z)      (non-linear squeeze)

Full forward pass:

  Input x
    │
    ▼
  z¹ = W¹·x + b¹  →  a¹ = ReLU(z¹)
    │
    ▼
  z² = W²·a¹ + b²  →  a² = ReLU(z²)
    │
    ▼
  z³ = W³·a² + b³  →  ŷ = Softmax(z³)
    │
    ▼
  Loss = CrossEntropy(ŷ, y)
```

### 🖼️ Diagram

```
Matrix Dimensions Through Forward Pass:

  Input: (batch_size, 784)
           │
           ▼
  W¹: (784, 512),  b¹: (1, 512)
  z¹ = X @ W¹ + b¹  →  shape: (batch_size, 512)
  a¹ = ReLU(z¹)
           │
           ▼
  W²: (512, 256),  b²: (1, 256)
  z² = a¹ @ W² + b²  →  shape: (batch_size, 256)
  a² = ReLU(z²)
           │
           ▼
  W³: (256, 10),  b³: (1, 10)
  z³ = a² @ W³ + b³  →  shape: (batch_size, 10)
  ŷ = Softmax(z³)
           │
           ▼
  Output: (batch_size, 10)  — probability per class
```

### ⚠️ Common Misconceptions
- **"The network makes a decision in the output layer only"** — it transforms representations at every layer
- **"Removing activation functions just simplifies the network"** — it makes ALL layers collapse into a single linear transformation
- **"Forward pass is just multiplication"** — the non-linearity is what makes depth meaningful

### 📝 Quiz (7 MCQs)

1. **What would happen if we removed all activation functions?**
   **Answer:** The network becomes a single linear transformation no matter how many layers: W³·W²·W¹·x = W_combined·x. Depth becomes meaningless.

2. **What is ŷ (y-hat)?**
   **Answer:** The model's predicted output — the estimate of the true label y.

3. **What is the role of the bias term b?**
   **Answer:** Shifts the activation threshold; allows the neuron to produce non-zero output even when all inputs are zero.

4. **In a forward pass, the operation z = W·x + b is:**
   *(A) Non-linear (B) Linear (C) Random (D) Discrete*
   **Answer:** (B) — Matrix multiplication and addition are linear. The activation function is what adds non-linearity.

5. **For batch_size=32 and input_dim=784, what is the shape of X?**
   **Answer:** (32, 784)

6. **What is the purpose of Softmax in the output layer?**
   **Answer:** Converts raw logits to a probability distribution — outputs are positive and sum to 1.

7. **What information does the forward pass store that the backward pass needs?**
   **Answer:** All intermediate values (z, a for each layer) — needed to compute gradients via the chain rule.

### 💬 Interview Questions & Answers

**Q: Why are activation functions necessary for depth to matter?**
**A:** Without non-linear activations, each layer performs a linear transformation: z = W·x + b. Composing linear transformations yields another linear transformation: W₂(W₁x + b₁) + b₂ = W_combined·x + b_combined. No matter how many layers you stack, the output is always a linear function of the input — equivalent to a single layer. Non-linear activations break this linearity, allowing the network to learn arbitrarily complex functions.

**Q: What is the shape of the weight matrix between layer of size 4 and layer of size 3?**
**A:** The weight matrix W has shape (4, 3) — rows correspond to input neurons, columns to output neurons. For a batch of samples X with shape (batch, 4), the output is X @ W with shape (batch, 3).

**Q: Walk me through a forward pass on a simple 2-layer network.**
**A:** Input x (shape: batch×features) enters Layer 1: z1 = x @ W1 + b1 (linear), a1 = ReLU(z1) (non-linear). Then Layer 2: z2 = a1 @ W2 + b2, ŷ = Softmax(z2). The activations a1 become the input to the next layer. Each layer extracts increasingly abstract features. The final ŷ is compared to the true label y using a loss function.

### 💻 Code Snippet

```python
import numpy as np

def relu(z):
    return np.maximum(0, z)

def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def forward_pass(X, W1, b1, W2, b2):
    z1 = X @ W1 + b1
    a1 = relu(z1)
    z2 = a1 @ W2 + b2
    y_hat = softmax(z2)
    return y_hat

# Example
X = np.random.randn(32, 784)     # 32 images, 784 pixels
W1 = np.random.randn(784, 256) * 0.01
b1 = np.zeros((1, 256))
W2 = np.random.randn(256, 10) * 0.01
b2 = np.zeros((1, 10))
y_hat = forward_pass(X, W1, b1, W2, b2)
print(f"Output shape: {y_hat.shape}")  # (32, 10)
print(f"Sums to 1: {y_hat[0].sum():.4f}")  # 1.0
```

---

<a name="23-backpropagation"></a>
## 2.3 Backpropagation

### 🧠 Real-World Analogy
After a lost football match, the coach assigns blame backward — the striker missed the shot, who got the bad pass, who received the bad distribution. Everyone's contribution to the loss is measured and corrected.

### 📖 Concept Deep-Dive

Backpropagation computes the gradient of the loss with respect to every weight in the network, using the chain rule of calculus. It's the algorithm that makes training deep networks possible.

```
Forward pass: compute predictions and loss
Backward pass: compute how much each weight contributed to the loss

Chain Rule:
  ∂Loss/∂W¹ = ∂Loss/∂ŷ × ∂ŷ/∂a² × ∂a²/∂z² × ∂z²/∂W¹

  Loss ──► Output Layer ──► Hidden Layer 2 ──► Hidden Layer 1
           ◄───────── gradients flow backward ──────────────

Each weight gets its gradient:
  w_new = w_old - lr × (∂Loss/∂w)
```

**Why It Works:**
- Chain rule decomposes a complex derivative into simple parts
- Each layer only needs the gradient from the layer in front of it
- Efficient: computed in one backward pass (not per-weight)

### 🖼️ Diagram

```
Backpropagation Flow:

  FORWARD ──────────────────────────────────────────►

  x → [Layer 1] → a¹ → [Layer 2] → a² → [Layer 3] → ŷ → Loss
                                                          │
  BACKWARD ◄──────────────────────────────────────────────┘
                                                          │
  ∂L/∂W³ = (∂L/∂ŷ)(∂ŷ/∂z³)(∂z³/∂W³)        ◄──────────┘
                                                          │
  ∂L/∂W² = (∂L/∂ŷ)(∂ŷ/∂z³)(∂z³/∂a²)(∂a²/∂z²)(∂z²/∂W²)
                                                          │
  ∂L/∂W¹ = ... chain continues through all layers ◄──────┘

Key insight: reuse intermediate gradients!
  ∂L/∂a² is computed once and used for ∂L/∂W² and ∂L/∂W¹
  This is why backprop is O(n) not O(n²)
```

### ⚠️ Common Misconceptions
- **"Backprop updates weights during the backward pass"** — it computes gradients only; the optimizer updates weights
- **"Backprop is unique to neural nets"** — it's just efficient reverse-mode automatic differentiation, applicable to any computational graph
- **"Backprop is the same as gradient descent"** — backprop computes gradients; gradient descent is the update rule that uses them

### 📝 Quiz (7 MCQs)

1. **What mathematical rule makes backpropagation work?**
   **Answer:** The chain rule of calculus — for composed functions f(g(x)), the derivative is f'(g(x))·g'(x).

2. **In which direction does information flow during backpropagation?**
   **Answer:** Output → Input (backward). Gradients flow from the loss back through each layer.

3. **What does backprop compute?**
   **Answer:** Gradients of the loss with respect to every weight (∂L/∂w for all w).

4. **Why is backprop efficient (O(n) instead of O(n²))?**
   **Answer:** Intermediate gradients are computed once and reused. Each layer's gradient depends only on the next layer's gradient, not on all layers independently.

5. **What is automatic differentiation (autograd)?**
   **Answer:** A general technique for computing exact gradients of arbitrary computational graphs. Backpropagation is reverse-mode autodiff applied to neural networks.

6. **What is the vanishing gradient problem in the context of backprop?**
   **Answer:** When gradients are multiplied through many layers, if each layer's gradient < 1, the product approaches 0. Early layers receive almost no gradient signal.

7. **What is gradient clipping?**
   **Answer:** Capping the gradient norm to prevent exploding gradients. If ||gradient|| > threshold, scale it down.

### 💬 Interview Questions & Answers

**Q: Explain backpropagation to a non-technical person.**
**A:** Imagine you're baking a cake and it tastes bad. You want to figure out which ingredient caused the problem. You work backward: the frosting was too sweet (too much sugar), which was because the base was bland (not enough vanilla), which was because you used the wrong flour. Each step traces blame backward to find which ingredients (weights) need adjusting and by how much. That's backpropagation — tracing blame backward through the recipe (network) to improve each ingredient (weight).

**Q: What is vanishing gradient and how does it relate to backprop?**
**A:** During backprop, gradients are multiplied through each layer via the chain rule. If the activation function's derivative is small (e.g., sigmoid maxes out at 0.25), then after N layers: 0.25^N → ≈ 0. This means weights in early layers barely change — they stop learning. Solutions: use ReLU (gradient = 1 for positive inputs), residual connections (add skip connections so gradients have a direct path), batch normalization (keeps activations in a healthy range).

**Q: How does automatic differentiation (autograd) differ from manual backprop?**
**A:** Manual backprop involves deriving gradient formulas by hand for each operation and implementing them. Autograd builds a computational graph during the forward pass and automatically applies the chain rule in reverse. Frameworks like PyTorch and TensorFlow use autograd — you define the forward pass, and gradients are computed automatically. This is more reliable (no math errors), more flexible (works with any differentiable computation), and much more convenient.

### 💻 Code Snippet

```python
import numpy as np

def backward_pass(X, y, z1, a1, z2, y_hat, W2):
    m = X.shape[0]

    # Output layer gradients
    dz2 = y_hat - y                          # (batch, 10)
    dW2 = (1/m) * a1.T @ dz2                 # (256, 10)
    db2 = (1/m) * np.sum(dz2, axis=0, keepdims=True)

    # Hidden layer gradients
    da1 = dz2 @ W2.T                         # (batch, 256)
    dz1 = da1 * (z1 > 0)                     # ReLU derivative
    dW1 = (1/m) * X.T @ dz1                  # (784, 256)
    db1 = (1/m) * np.sum(dz1, axis=0, keepdims=True)

    return dW1, db1, dW2, db2

# Chain rule in action:
# ∂L/∂W1 = ∂L/∂ŷ · ∂ŷ/∂z2 · ∂z2/∂a1 · ∂a1/∂z1 · ∂z1/∂W1
```

---

<a name="24-optimizers"></a>
## 2.4 Optimizers

### 🧠 Real-World Analogy
Gradient descent is a hiker. SGD is a hiker who takes random shortcuts. Momentum is a hiker with a shopping cart that builds speed downhill. Adam is a hiker with GPS, memory of terrain, and adaptive stride.

### 📖 Concept Deep-Dive

Optimizers define HOW weights are updated using the gradients computed by backpropagation.

```
SGD:
  w ← w - lr × gradient
  (Simple, noisy, can escape local minima)

Momentum:
  velocity ← β·velocity + gradient
  w ← w - lr × velocity
  (Builds up speed in consistent directions)

Adam (Adaptive Moment Estimation):
  m ← β₁·m + (1-β₁)·gradient         (first moment — mean)
  v ← β₂·v + (1-β₂)·gradient²        (second moment — variance)
  w ← w - lr × m̂ / (√v̂ + ε)
  
  Each weight gets its own adaptive learning rate
  Sparse gradients → larger steps; frequent gradients → smaller steps
```

### Comparison

| Optimizer     | Speed | Stability | Hyperparams    | Best For           |
|--------------|-------|-----------|----------------|--------------------|
| SGD           | Slow  | Noisy     | lr             | Simple tasks       |
| SGD+Momentum  | Medium| Better    | lr, β          | CNNs               |
| RMSProp       | Fast  | Good      | lr, β          | RNNs               |
| Adam          | Fast  | Great     | lr, β₁, β₂     | Default choice     |
| AdamW         | Fast  | Best      | + weight decay | Transformers       |

### 🖼️ Diagram

```
SGD vs Momentum vs Adam in Loss Landscape:

SGD (noisy path):
  ●→● ↗ ●→ ● → ●→● ↗ ●
       ↘         ↘
  Oscillates, slow convergence

Momentum (smoothed path):
  ● → ● → ● → ● → ●
  Smooth trajectory, faster

Adam (adaptive + momentum):
  ● → ● → ●
  Fast, stable, adaptive step sizes

Narrow Valley Problem:
  SGD:    ↗↘↗↘↗↘ (oscillates walls)
  Momentum: ↗→↘→↗ (smooths out)
  Adam:     ↗→↘→  (adapts per-dimension)
```

### ⚠️ Common Misconceptions
- **"Adam is always the best optimizer"** — SGD with momentum often generalizes better for image classification (ResNet, VGG)
- **"Learning rate is the only hyperparameter that matters"** — β₁, β₂, weight decay all matter
- **"Adam needs no tuning"** — default lr=0.001 works often, but tuning improves results

### 📝 Quiz (7 MCQs)

1. **What problem does Momentum solve in SGD?**
   **Answer:** Oscillation in narrow loss valleys and slow convergence. Momentum accumulates velocity in consistent gradient directions, smoothing the update trajectory.

2. **What does Adam's "adaptive" mean?**
   **Answer:** Different learning rates per parameter, based on gradient history. Parameters with large, frequent gradients get smaller steps; parameters with sparse gradients get larger steps.

3. **Which optimizer is the default recommendation for most tasks?**
   **Answer:** Adam — it's fast, stable, and works well with default hyperparameters (lr=0.001, β₁=0.9, β₂=0.999).

4. **What is weight decay and how does AdamW differ from Adam?**
   **Answer:** Weight decay directly shrinks weights: w ← w - lr×λ×w. Adam applies L2 regularization through the gradient, which gets scaled by the adaptive lr (not true weight decay). AdamW decouples weight decay from the adaptive gradient, applying it directly — this matches the regularization intent better.

5. **Why might SGD outperform Adam in some cases?**
   **Answer:** SGD with momentum tends to converge to flatter minima (better generalization). Adam's per-parameter adaptation can converge to sharper minima. For image classification with well-tuned SGD+momentum, this often yields better test accuracy.

6. **What is the role of ε (epsilon) in Adam?**
   **Answer:** A small constant (1e-8) added to prevent division by zero when the second moment v is very small.

7. **What is a learning rate schedule?**
   **Answer:** A strategy to change the learning rate during training (e.g., decay over time, warmup then decay). Works with any optimizer to improve convergence.

### 💬 Interview Questions & Answers

**Q: Why might SGD outperform Adam in some cases (e.g., image classification with ResNet)?**
**A:** Research (Keskar et al., 2017) shows that Adam tends to converge to sharper minima — regions where the loss surface curves steeply, which generalize worse. SGD with momentum, being noisier and less adaptive, tends to find flatter minima where the loss is stable under weight perturbation. For image classification tasks with strong architectures (ResNet) and proper data augmentation, SGD + momentum + learning rate scheduling is the standard and often beats Adam by 1-2% accuracy.

**Q: What is weight decay and how does AdamW differ from Adam?**
**A:** Weight decay is L2 regularization: subtract λ·w from weights each step. Adam implements this as adding λ·w to the gradient, which then gets divided by the adaptive learning rate (√v̂). This means the actual regularization strength varies per parameter — not true weight decay. AdamW (Loshchilov & Hutter, 2019) decouples weight decay from the Adam update: first do the Adam step, then apply w ← w - lr·λ·w directly. This restores the intended regularization effect and improves generalization, especially for Transformers.

**Q: What is the learning rate schedule and why is it important?**
**A:** A learning rate schedule changes the lr during training. Early training benefits from larger lr (exploration), while later training needs smaller lr (fine-tuning). Common schedules: step decay (halve lr every N epochs), cosine decay (smooth decrease), warmup + decay (start small, increase, then decrease — used in Transformers). Without scheduling, the optimizer may oscillate around the minimum or converge too slowly.

### 💻 Code Snippet

```python
import numpy as np

class AdamOptimizer:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}  # first moment
        self.v = {}  # second moment
        self.t = 0   # time step

    def update(self, params, grads):
        self.t += 1
        for key in params:
            if key not in self.m:
                self.m[key] = np.zeros_like(params[key])
                self.v[key] = np.zeros_like(params[key])

            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grads[key]
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * grads[key]**2

            m_hat = self.m[key] / (1 - self.beta1**self.t)
            v_hat = self.v[key] / (1 - self.beta2**self.t)

            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return params
```

---

<a name="25-overfitting--regularization"></a>
## 2.5 Overfitting & Regularization

### 🧠 Real-World Analogy
Memorizing vs. understanding. A student who memorizes past exam questions fails new questions. Regularization forces the student to understand patterns, not memorize answers.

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

Training Loss vs Validation Loss:

  Loss
   │ ╲
   │  ╲  training (keeps decreasing)
   │   ╲
   │    ╲___________
   │   ╱╲
   │  ╱  ╲ ← validation (starts increasing!)
   │ ╱    ╲
   │╱      ● ← STOP HERE (early stopping)
   └──────────────────► epochs

L1 vs L2 Effect on Weights:
  L1: many weights → exactly 0 (sparse)
  L2: all weights → small but non-zero (distributed)
```

### ⚠️ Common Misconceptions
- **"Adding more data always fixes overfitting"** — only if the data is relevant and diverse
- **"Regularization always helps"** — too much causes underfitting
- **"Dropout and L2 do the same thing"** — L2 penalizes magnitude; dropout adds stochasticity

### 📝 Quiz (7 MCQs)

1. **What is the key symptom of overfitting?**
   **Answer:** Low training loss, high validation/test loss. The model memorizes training data instead of learning generalizable patterns.

2. **What does dropout do during training?**
   **Answer:** Randomly sets neuron outputs to zero with probability p, preventing co-adaptation and acting as an ensemble of sub-networks.

3. **L1 regularization tends to produce what kind of weights?**
   **Answer:** Sparse — many weights become exactly zero, effectively performing feature selection.

4. **When does early stopping trigger?**
   **Answer:** When validation loss starts increasing (or stops decreasing) for a specified number of epochs (patience).

5. **What is batch normalization's regularization effect?**
   **Answer:** Each mini-batch introduces noise in the mean and variance computation, which acts as mild regularization (similar to dropout).

6. **What is the relationship between model capacity and overfitting?**
   **Answer:** Higher capacity (more parameters) increases the risk of overfitting. The model can memorize training data. Regularization constrains effective capacity.

7. **What is data augmentation?**
   **Answer:** Creating new training examples by applying transformations to existing data (rotation, flipping, cropping for images; synonym replacement, back-translation for text).

### 💬 Interview Questions & Answers

**Q: What is the bias-variance tradeoff?**
**A:** Bias = error from wrong assumptions (underfitting). Variance = error from sensitivity to training data fluctuations (overfitting). Simple models: high bias, low variance. Complex models: low bias, high variance. Total error = bias² + variance + noise. The goal is finding the complexity sweet spot. Regularization lets you use complex models (low bias) while controlling variance.

**Q: How does dropout act as an ensemble method?**
**A:** Each forward pass samples a different sub-network (different neurons active). Training with dropout trains 2ⁿ sub-networks with shared weights. At inference, all neurons are active with weights scaled by (1-p), approximating the geometric mean of all sub-network outputs — equivalent to model averaging/ensembling without the computational cost of training multiple models.

**Q: When would you use L1 vs. L2 regularization?**
**A:** L1: when you want feature selection (sparse model), have many potentially irrelevant features, need interpretability (zero weights = unimportant features). L2: when most features are relevant, you want smooth weight distributions, preventing any single feature from dominating. In practice, L2 (weight decay) is more common in deep learning. Elastic Net combines both.

### 💻 Code Snippet

```python
import numpy as np

def apply_dropout(X, p=0.5, training=True):
    if not training:
        return X
    mask = (np.random.rand(*X.shape) > p).astype(float)
    return X * mask / (1 - p)  # inverted dropout

class EarlyStopping:
    def __init__(self, patience=10):
        self.patience = patience
        self.counter = 0
        self.best_loss = float('inf')

    def check(self, val_loss):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
            return False  # don't stop
        self.counter += 1
        return self.counter >= self.patience  # stop if patience exceeded
```

---

<a name="26-batch-epoch--learning-rate-scheduling"></a>
## 2.6 Batch, Epoch & Learning Rate Scheduling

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
   └──────────────────────────► epochs
```

### ⚠️ Common Misconceptions
- **"Epoch and iteration are the same"** — iteration = one batch update; epoch = one full pass through data
- **"Learning rate should be constant"** — schedules dramatically improve convergence
- **"Larger batches always help"** — very large batches can hurt generalization

### 📝 Quiz (7 MCQs)

1. **If dataset = 8,000 samples and batch = 32, how many steps per epoch?**
   **Answer:** 8,000 / 32 = 250 steps.

2. **What is the purpose of learning rate warmup in Transformer training?**
   **Answer:** At the start, weights are random and large gradients can cause instability. Warmup gradually increases lr, allowing the model to find a reasonable region before taking large steps.

3. **What is the difference between an iteration and an epoch?**
   **Answer:** Iteration = one batch update. Epoch = one complete pass through the entire training dataset.

4. **The linear scaling rule says: if batch size is multiplied by k, then:**
   *(A) lr should be divided by k (B) lr should be multiplied by k (C) lr stays the same (D) lr should be squared*
   **Answer:** (B) — Linear scaling rule (Goyal et al., 2017).

5. **What is cosine annealing with warm restarts?**
   **Answer:** Cosine decay of lr, but periodically resetting lr to maximum (warm restart). Each cycle explores new regions with high lr before fine-tuning with low lr.

6. **Why might smaller batch sizes generalize better?**
   **Answer:** More gradient noise acts as implicit regularization, helping escape sharp minima and find flatter regions that generalize better.

7. **What is a learning rate finder?**
   **Answer:** A technique (Leslie Smith) that exponentially increases lr from very small to very large while tracking loss. The optimal lr is where loss decreases fastest.

### 💬 Interview Questions & Answers

**Q: What is the effect of batch size on generalization?**
**A:** Smaller batches have noisier gradient estimates, which acts as implicit regularization — it helps the optimizer find flat minima that generalize better. Larger batches have cleaner gradients but can converge to sharp minima. Very large batches also need learning rate warmup and special optimizers (LARS/LAMB). The sweet spot is typically 32-256 for most tasks.

**Q: Explain cosine annealing with warm restarts.**
**A:** The learning rate follows a cosine curve from lr_max to lr_min over T epochs. With warm restarts, after each cycle, lr resets to lr_max and the cycle length may increase (T_i = T_0 × T_mult). This allows the optimizer to: (1) explore broadly with high lr at restart, (2) fine-grain with low lr at cycle end, (3) escape local minima at each restart. Proposed by Loshchilov & Hutter (2017).

**Q: How would you tune batch size and learning rate together?**
**A:** (1) Start with batch=32, use lr finder to find best lr. (2) If scaling batch to 128 (4×), scale lr to 4× your found value. (3) Add warmup for large batches. (4) Monitor validation loss — if generalization degrades, reduce batch or add regularization. (5) For very large batches (>8k), use LARS or LAMB optimizers. Always validate empirically.

### 💻 Code Snippet

```python
import numpy as np

def step_decay(lr_init, epoch, drop=0.5, epochs_drop=10):
    return lr_init * (drop ** (epoch // epochs_drop))

def cosine_annealing(lr_max, lr_min, epoch, T_max):
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + np.cos(np.pi * epoch / T_max))

def warmup_lr(step, warmup_steps, lr_peak):
    return lr_peak * min(1.0, step / warmup_steps)

# Example: warmup + cosine decay (Transformer-style)
lrs = []
for step in range(10000):
    if step < 1000:
        lr = warmup_lr(step, 1000, 0.001)
    else:
        lr = cosine_annealing(0.001, 0.00001, step - 1000, 9000)
    lrs.append(lr)
# Plot: plt.plot(lrs) shows warmup ramp then cosine decay
```

---

## Quick Reference: Phase 2 Key Formulas

```
Forward Pass:    z = W·x + b,  a = activation(z)
Backward Pass:   ∂L/∂W = ∂L/∂a · ∂a/∂z · ∂z/∂W  (chain rule)
SGD:             w ← w - lr × gradient
Momentum:        v ← β·v + gradient,  w ← w - lr × v
Adam:            m ← β₁·m + (1-β₁)·g,  v ← β₂·v + (1-β₂)·g²
                 w ← w - lr × m̂/(√v̂ + ε)
L2 Regularizer:  L_total = L_data + λ·Σw²
Dropout:         training: randomly zero with prob p
                 inference: scale weights by (1-p)
```

---

*Each section follows: Analogy → Concept → Diagram → Misconceptions → Quiz → Interview Answers → Code*
