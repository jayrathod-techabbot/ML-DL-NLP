# Phase 3 — Convolutional Neural Networks (CNN)

> **Goal:** Understand how spatial structure in images is exploited through convolution.



---

## Topic Structure

```
┌─────────────────────────────────────────────────────────────┐
│  TOPIC 3.x — Topic Name                                     │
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

- [3.1 Why Convolution?](#31-why-convolution)
- [3.2 Filters, Stride & Padding](#32-filters-stride--padding)
- [3.3 Pooling & Feature Maps](#33-pooling--feature-maps)
- [3.4 Famous CNN Architectures](#34-famous-cnn-architectures)
- [3.5 Transfer Learning](#35-transfer-learning)

---

<a name="31-why-convolution"></a>
## 3.1 Why Convolution?

### 🧠 Real-World Analogy
Instead of reading every pixel independently (like ANN), a CNN uses a sliding magnifying glass to look for local patterns — edges, textures, shapes — then combines them.

### 📖 Concept Deep-Dive

Fully connected networks on images waste parameters because they don't exploit spatial structure. A CNN uses small filters that slide across the image, detecting patterns regardless of position.

```
ANN on 28×28 image:
  784 inputs × 512 neurons = 401,408 weights for ONE layer
  Doesn't use spatial structure at all (pixel at [0,0] connected same as [14,14])

CNN on 28×28 image:
  3×3 filter has only 9 weights
  The SAME filter slides over the whole image (weight sharing)
```

**Three key advantages:**
1. **Weight sharing** — same filter applied everywhere (fewer parameters)
2. **Local connectivity** — each neuron only looks at a small patch
3. **Translation equivariance** — pattern detected regardless of position

### 🖼️ Diagram

```
┌──────────────────┐
│  ░ ░ ░ ░ ░ ░ ░  │   ← Image
│  ░ ░ █ █ █ ░ ░  │
│  ░ ░ █ █ █ ░ ░  │   3×3 filter slides here
│  ░ ░ █ █ █ ░ ░  │   ──────────────────────►
│  ░ ░ ░ ░ ░ ░ ░  │
└──────────────────┘

Result: translation invariant (cat in corner = cat in center)

Feature Hierarchy (what CNN layers learn):
  Layer 1: edges, gradients
  Layer 2: textures, corners
  Layer 3: object parts (eyes, wheels)
  Layer 4+: full objects (faces, cars)
```

### ⚠️ Common Misconceptions
- **"CNNs only work for images"** — they work for any grid-structured data (audio spectrograms, text sequences, time series)
- **"Weight sharing limits expressiveness"** — it's a strength: fewer params, better generalization, translation invariance

### 📝 Quiz (7 MCQs)

1. **What is "weight sharing" in CNNs?**
   **Answer:** The same filter weights are applied at every spatial location across the input. A single set of 9 weights (3×3) covers the entire image.

2. **Why do CNNs need fewer parameters than fully connected networks for images?**
   **Answer:** Local connectivity (small filters instead of connecting every pixel) + weight sharing (same filter everywhere) dramatically reduce parameter count.

3. **What property allows CNNs to detect an object regardless of its position?**
   **Answer:** Translation equivariance — the same filter applied everywhere means the same pattern is detected no matter where it appears.

4. **A 28×28 image with a 3×3 filter (no padding, stride 1) produces what output size?**
   **Answer:** (28-3+1) × (28-3+1) = 26×26

5. **What is the "receptive field" of a neuron in a CNN?**
   **Answer:** The region of the original input that influences that neuron's output. It grows with each layer.

6. **How many parameters does a single 3×3 filter on a grayscale image have?**
   **Answer:** 9 weights + 1 bias = 10 parameters.

7. **If you have 32 filters of size 3×3 on a 3-channel (RGB) input, how many parameters?**
   **Answer:** 32 × (3×3×3 + 1) = 32 × 28 = 896 parameters.

### 💬 Interview Questions & Answers

**Q: What is the inductive bias of a CNN?**
**A:** CNNs assume: (1) local spatial structure matters — nearby pixels are more related than distant ones, (2) the same pattern can appear anywhere in the image (translation equivariance), (3) hierarchical composition — complex patterns are built from simpler ones. These biases make CNNs extremely data-efficient for visual tasks but inappropriate for data without spatial structure (e.g., tabular data).

**Q: Why are fully connected networks inappropriate for raw image data?**
**A:** FC networks have O(n²) parameters for n pixels — a 224×224 image has 150,528 pixels, so a single FC layer to 1000 neurons needs 150M+ weights. They also ignore spatial structure: a pixel at (0,0) and (223,223) are treated identically. CNNs solve both issues with local connectivity (small filters) and weight sharing (same filter everywhere).

**Q: What is the difference between translation equivariance and translation invariance?**
**A:** Equivariance: if the input shifts, the feature map shifts by the same amount (convolution is equivariant). Invariance: if the input shifts, the output doesn't change (pooling provides approximate invariance). Classification needs invariance; detection needs equivariance.

### 💻 Code Snippet

```python
import numpy as np

def conv2d(image, kernel, stride=1, padding=0):
    """Simple 2D convolution for a single channel"""
    if padding > 0:
        image = np.pad(image, padding, mode='constant', constant_values=0)
    
    h, w = image.shape
    kh, kw = kernel.shape
    out_h = (h - kh) // stride + 1
    out_w = (w - kw) // stride + 1
    output = np.zeros((out_h, out_w))
    
    for i in range(out_h):
        for j in range(out_w):
            region = image[i*stride:i*stride+kh, j*stride:j*stride+kw]
            output[i, j] = np.sum(region * kernel)
    return output

# Edge detection kernel
kernel = np.array([[-1, -1, -1],
                    [-1,  8, -1],
                    [-1, -1, -1]])
image = np.random.rand(28, 28)
edges = conv2d(image, kernel)
print(f"Input: {image.shape} → Output: {edges.shape}")  # (28,28) → (26,26)
```

---

<a name="32-filters-stride--padding"></a>
## 3.2 Filters, Stride & Padding

### 🧠 Real-World Analogy
The filter is a stencil. Stride is how far you slide it each step. Padding is adding a border of zeros so the stencil can start at the edge.

### 📖 Concept Deep-Dive

```
Input: 5×5    Filter: 3×3    Stride: 1    Padding: 0

Output size = (Input - Filter + 2×Padding) / Stride + 1
            = (5 - 3 + 0) / 1 + 1 = 3

With Padding=1 → Output = 5×5 (same size as input)
```

### 🖼️ Diagram

```
What Different Filters Detect:

Horizontal edge filter:    Vertical edge filter:    Blur filter:
 1  1  1                   1  0 -1                  1/9  1/9  1/9
 0  0  0                   1  0 -1                  1/9  1/9  1/9
-1 -1 -1                   1  0 -1                  1/9  1/9  1/9

Stride 1:                    Stride 2:
  ┌─┐┌─┐┌─┐                   ┌─┐  ┌─┐
  │1││2││3│                   │1│  │3│
  └─┘└─┘└─┘                   └─┘  └─┘
  ┌─┐┌─┐┌─┐
  │4││5││6│
  └─┘└─┘└─┘
  Fine-grained                 Downsampled
```

### ⚠️ Common Misconceptions
- **"Larger filters capture more context"** — stacking 3×3 layers is more efficient than one large filter (same receptive field, fewer params, more non-linearity)
- **"Padding always preserves size"** — only with stride 1 and appropriate padding

### 📝 Quiz (7 MCQs)

1. **What does stride control?**
   **Answer:** How many pixels the filter moves per step. Larger stride = smaller output.

2. **Why do we use padding?**
   **Answer:** Preserve spatial dimensions and allow the filter to process edge pixels. Without padding, the output shrinks by (filter_size - 1) each layer.

3. **A 7×7 input with 3×3 filter, stride=1, padding=0 produces what output size?**
   **Answer:** (7-3+0)/1 + 1 = 5×5

4. **What is "same" padding?**
   **Answer:** Padding that keeps the output size equal to the input size (for stride 1). Formula: padding = (filter_size - 1) / 2.

5. **What are 1×1 convolutions used for?**
   **Answer:** Channel mixing — combining information across channels without changing spatial dimensions. Used for dimensionality reduction (e.g., 256→64 channels).

6. **Two stacked 3×3 convolutions have the same receptive field as one ___ convolution.**
   **Answer:** 5×5 — but with fewer parameters (18 vs 25 per channel) and more non-linearity.

7. **A 32×32 input with 5×5 filter, stride=2, padding=2 → output size?**
   **Answer:** (32-5+4)/2 + 1 = 16×16

### 💬 Interview Questions & Answers

**Q: What is the difference between valid and same padding?**
**A:** Valid (no padding): output shrinks by (k-1). Same: output size equals input size (requires padding = ⌊k/2⌋). Valid reduces dimensions naturally; same preserves dimensions for deeper stacking.

**Q: How does stride affect the output resolution and computation?**
**A:** Stride s reduces output size by factor s in each dimension, reducing computation by s². Stride 2 halves spatial dimensions (4× fewer positions). This is an alternative to pooling for downsampling.

**Q: What are 1×1 convolutions used for?**
**A:** (1) Channel reduction: 1×1 conv from 256→64 channels reduces computation for subsequent layers. (2) Adding non-linearity without changing spatial size. (3) Used in GoogLeNet's Inception modules and ResNet bottlenecks.

### 💻 Code Snippet

```python
import numpy as np

def conv_output_size(input_size, kernel_size, stride, padding):
    return (input_size - kernel_size + 2 * padding) // stride + 1

# Examples
print(conv_output_size(32, 3, 1, 0))  # 30
print(conv_output_size(32, 3, 1, 1))  # 32 (same padding)
print(conv_output_size(32, 3, 2, 1))  # 16 (downsampled)
print(conv_output_size(32, 5, 2, 2))  # 16
```

---

<a name="33-pooling--feature-maps"></a>
## 3.3 Pooling & Feature Maps

### 🧠 Real-World Analogy
After examining details, you zoom out to summarize. Max pooling keeps the strongest signal from each region — like asking "was there an edge here?" rather than where exactly.

### 📖 Concept Deep-Dive

Pooling reduces spatial dimensions while preserving the most important information. It provides a form of translation invariance.

```
Feature Map (after convolution):     Max Pooling (2×2, stride=2):

  ┌───────────────────┐               ┌───────────┐
  │  1   3   2   4    │               │  3   4    │
  │  5   6   1   2    │  ──────────►  │  6   7    │
  │  0   2   7   1    │               └───────────┘
  │  3   1   4   2    │
  └───────────────────┘
  Takes the MAX from each 2×2 window → reduces spatial size by 2×

Global Average Pooling (GAP):
  Takes the AVERAGE of the entire feature map → single number per channel
  Used before classification head in modern CNNs (replaces flatten + dense)
```

### 🖼️ Diagram

```
Max Pooling Operation (2×2, stride=2):

  ┌───┬───┐       ┌───┐
  │ 3 │ 1 │       │   │
  ├───┼───┤  →    │ 3 │  (max of each window)
  │ 2 │ 4 │       │   │
  └───┴───┘       └───┘

Global Average Pooling:

  ┌─────────┐       ┌───┐
  │ 1 2 3   │       │   │
  │ 4 5 6   │  →    │5.0│  (average of all 9 values)
  │ 7 8 9   │       │   │
  └─────────┘       └───┘

Why Pooling Matters:
  ✓ Reduces spatial dimensions (faster computation)
  ✓ Creates position invariance
  ✓ Controls overfitting (fewer parameters downstream)
```

### ⚠️ Common Misconceptions
- **"Max pooling is always better"** — average pooling (especially global average pooling) often performs better in modern architectures
- **"Pooling is required"** — strided convolutions can replace pooling entirely

### 📝 Quiz (6 MCQs)

1. **What does max pooling extract from a 2×2 window?**
   **Answer:** The maximum value — the strongest activation in that region.

2. **What is the effect of pooling on spatial dimensions?**
   **Answer:** Reduces them — typically by half (2×2 pool with stride 2).

3. **What is Global Average Pooling used for?**
   **Answer:** Replacing flatten + fully connected layers before classification. Takes the average of each feature map → one value per channel.

4. **Max pooling is NOT differentiable everywhere. How is this handled?**
   **Answer:** The gradient flows only through the position that had the maximum value (routing gradient to the "winner"). Other positions get zero gradient.

5. **Why does pooling help with translation invariance?**
   **Answer:** Small shifts in the input may not change which value is the maximum in each pooling window, making the output robust to small translations.

6. **What is the difference between max pooling and average pooling?**
   **Answer:** Max pooling takes the strongest activation (sharp, sparse). Average pooling takes the mean (smooth, considers all values).

### 💬 Interview Questions & Answers

**Q: Why has average pooling largely replaced max pooling in modern architectures?**
**A:** Average pooling considers all activations in the window, not just the maximum. This provides smoother gradients (no sparse gradient paths) and acts as a form of regularization. Global Average Pooling (GAP) specifically replaces fully connected layers, dramatically reducing parameters and overfitting. ResNet and most modern architectures use GAP before the final classification layer.

**Q: What is the stride of the pooling window and how does it affect output?**
**A:** Typically stride equals the pool size (e.g., 2×2 pool, stride 2). This means non-overlapping windows, reducing output size by the pool factor. Overlapping pooling (e.g., 3×3 pool, stride 2) is sometimes used for finer-grained downsampling.

**Q: When would you avoid pooling?**
**A:** In tasks requiring spatial precision: semantic segmentation (U-Net), super-resolution, and generative models. These need full spatial resolution, so they use transposed convolutions or skip connections instead of pooling.

### 💻 Code Snippet

```python
import numpy as np

def max_pool2d(feature_map, pool_size=2, stride=2):
    h, w = feature_map.shape
    out_h = (h - pool_size) // stride + 1
    out_w = (w - pool_size) // stride + 1
    output = np.zeros((out_h, out_w))
    
    for i in range(out_h):
        for j in range(out_w):
            region = feature_map[i*stride:i*stride+pool_size,
                                  j*stride:j*stride+pool_size]
            output[i, j] = np.max(region)
    return output

def global_avg_pool(feature_map):
    """Average of entire feature map → single value"""
    return np.mean(feature_map)

# Example
fm = np.random.rand(4, 4)
print(f"Input shape: {fm.shape}")
pooled = max_pool2d(fm)
print(f"After 2x2 max pool: {pooled.shape}")  # (2, 2)
```

---

<a name="34-famous-cnn-architectures"></a>
## 3.4 Famous CNN Architectures

### 🧠 Real-World Analogy
The evolution of aircraft — from the Wright Brothers' plane (LeNet) to a fighter jet (ResNet). Each generation solved a specific problem.

### 📖 Concept Deep-Dive

```
Timeline of CNN Evolution:

1998  LeNet-5      ─── First practical CNN (handwritten digits)
                        [Conv→Pool→Conv→Pool→FC→FC→Output]

2012  AlexNet      ─── Won ImageNet by huge margin; ReLU + Dropout + GPU
                        5 conv layers, 3 FC layers, 60M parameters

2014  VGGNet       ─── Depth through simplicity (3×3 filters only)
                        VGG-16 (16 layers), VGG-19 — very regular structure

2015  GoogLeNet    ─── Inception modules: multiple filter sizes in parallel
                        Deeper but fewer parameters than VGG

2015  ResNet       ─── Skip connections solve vanishing gradient for VERY deep nets
                        ResNet-50, ResNet-152 — 152 layers!

2017  DenseNet     ─── Every layer connects to all subsequent layers
                        Maximum feature reuse
```

### 🖼️ Diagram

```
ResNet Skip Connection:

  Input x ──────────────────────────────┐
    │                                    │ (identity shortcut)
    ▼                                    ▼
  [Conv → BN → ReLU → Conv → BN] ──► [Add] → ReLU → Output

  Key insight: learn residual F(x) = H(x) - x
  If identity is optimal, F(x) = 0 is easy to learn

Inception Module:

  Input ──┬──[1×1 conv]─────────────────────┐
          ├──[1×1 conv]→[3×3 conv]───────────┤
          ├──[1×1 conv]→[5×5 conv]───────────┼──► Concat
          └──[3×3 maxpool]→[1×1 conv]────────┘

  Multiple receptive fields in parallel
```

### ⚠️ Common Misconceptions
- **"Deeper always = better"** — without skip connections, very deep plain networks actually perform worse (degradation problem)
- **"ResNet learns the skip connection"** — it learns the residual (the difference), the skip connection is fixed

### 📝 Quiz (8 MCQs)

1. **What problem did ResNet solve with skip connections?**
   **Answer:** The vanishing gradient problem in very deep networks, and the degradation problem (deeper plain networks performing worse than shallower ones).

2. **What made AlexNet revolutionary in 2012?**
   **Answer:** First CNN to win ImageNet by a large margin, proving deep learning works at scale. Introduced ReLU (fast training), dropout (regularization), GPU training, and data augmentation.

3. **VGGNet's key design decision was?**
   **Answer:** Using only 3×3 convolution filters, stacked deeply. Simple, uniform architecture that proved depth matters.

4. **What is the Inception module?**
   **Answer:** Parallel branches with different filter sizes (1×1, 3×3, 5×5) that capture features at multiple scales simultaneously. Results are concatenated.

5. **ResNet's skip connection computes:**
   *(A) y = F(x) (B) y = F(x) + x (C) y = F(x) × x (D) y = x*
   **Answer:** (B) — y = F(x) + x. The network learns the residual F(x).

6. **DenseNet connects each layer to:**
   *(A) Only the next layer (B) All subsequent layers (C) Only the output (D) Random layers*
   **Answer:** (B) — Every layer receives input from ALL preceding layers.

7. **How many layers does ResNet-152 have?**
   **Answer:** 152 layers (with skip connections making training feasible).

8. **Why are 3×3 filters preferred over larger filters?**
   **Answer:** Two 3×3 layers = same receptive field as one 5×5, but with fewer parameters (18 vs 25 per channel), more non-linearity, and deeper representation.

### 💬 Interview Questions & Answers

**Q: Explain the residual connection in ResNet mathematically.**
**A:** A residual block computes: y = F(x) + x, where F(x) is the residual function (typically 2-3 conv layers). The shortcut connection x is simply added. This reformulates learning: instead of learning H(x) directly, the network learns F(x) = H(x) - x (the residual). If the identity mapping is optimal, learning F(x) = 0 is trivially easy (just zero out the conv layers). This solves the degradation problem — adding more layers never degrades performance.

**Q: What is the Inception module and what problem does it address?**
**A:** The Inception module addresses the question: "what filter size is best?" Instead of choosing one, it uses multiple filter sizes in parallel (1×1, 3×3, 5×5, and max pooling) and concatenates the results. 1×1 convolutions reduce channel dimensions before expensive operations, keeping computation manageable. This captures both local (1×1, 3×3) and broader (5×5) context simultaneously.

**Q: Why is EfficientNet considered more principled than ResNet?**
**A:** EfficientNet uses compound scaling — systematically scaling network depth, width, and input resolution together using a fixed ratio (φ). Previous architectures scaled these dimensions independently. EfficientNet found that balancing all three dimensions (depth = α^φ, width = β^φ, resolution = γ^φ, where α·β²·γ² ≈ 2) yields better accuracy-efficiency tradeoffs than arbitrary scaling.

### 💻 Code Snippet

```python
import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual  # skip connection
        out = self.relu(out)
        return out

# One block: x → [Conv-BN-ReLU-Conv-BN] + x → ReLU
block = ResidualBlock(64)
x = torch.randn(1, 64, 32, 32)
print(f"Input: {x.shape} → Output: {block(x).shape}")  # same shape
```

---

<a name="35-transfer-learning"></a>
## 3.5 Transfer Learning

### 🧠 Real-World Analogy
Hiring a doctor trained in general medicine and then specializing them in cardiology. You don't retrain everything from scratch — just the last part.

### 📖 Concept Deep-Dive

```
Pretrained Model (ImageNet — 1M images, 1000 classes):
  [Conv layers — general features: edges, textures, objects]
            │
            ▼ Freeze these weights (or fine-tune slowly)
  [FC layers — ImageNet-specific]
            │
            ✂ Remove these
            │
            ▼ Add new head
  [New FC layers — your task: cats vs. dogs, cancer vs. normal]

Strategies:
  Feature Extraction:  freeze all conv layers, train only new head
  Fine-tuning:         unfreeze last few layers, train with very low lr
  Full fine-tuning:    unfreeze all, use tiny lr (risky without lots of data)

Data Size vs. Strategy:
  Small data, similar domain → Feature Extraction
  Large data, different domain → Full Fine-Tuning
```

### 🖼️ Diagram

```
Freezing Layers:

  [Conv1] ←── FROZEN (general features: edges)
  [Conv2] ←── FROZEN (textures)
  [Conv3] ←── FROZEN (object parts)
  [Conv4] ←── FROZEN (high-level features)
  [FC]    ←── REMOVED (ImageNet-specific)
  [New FC] ←── TRAINED (your task)

Learning Rate Strategy for Fine-Tuning:
  Conv layers: lr = 1e-5 (very small — don't destroy pretrained features)
  New head:    lr = 1e-3 (standard — learn the new task)
```

### ⚠️ Common Misconceptions
- **"Transfer learning always helps"** — if target domain is very different (e.g., medical X-rays vs. natural images), features may not transfer well
- **"You should always fine-tune everything"** — feature extraction often works better with small datasets
- **"Pretrained means perfect"** — pretrained features may contain biases from the source dataset

### 📝 Quiz (8 MCQs)

1. **What does "freezing" layers mean?**
   **Answer:** Their weights are not updated during training (no gradient computation). They still participate in forward pass.

2. **Why is transfer learning useful with small datasets?**
   **Answer:** Pretrained models have already learned useful feature extractors from millions of images. You only need to learn the task-specific decision boundary.

3. **Which layers of a pretrained CNN are most task-specific?**
   **Answer:** The final fully connected layers — they map features to specific classes. Earlier layers learn more general features (edges, textures).

4. **What is "fine-tuning"?**
   **Answer:** Unfreezing some pretrained layers and training them with a very small learning rate, adapting them to the new task while preserving useful features.

5. **What is catastrophic forgetting?**
   **Answer:** When fine-tuning with a high learning rate destroys the pretrained features, causing the model to "forget" what it learned. The model loses generalization ability.

6. **When should you use feature extraction over fine-tuning?**
   **Answer:** With very small datasets or when the target domain is similar to the source domain. Freeze all pretrained layers, train only the new head.

7. **What is domain adaptation?**
   **Answer:** Techniques to bridge the gap between source domain (pretrained data) and target domain (your data) when they differ significantly.

8. **Typical transfer learning workflow for image classification:**
   **Answer:** Load pretrained model → remove original classifier → add new classifier head → freeze backbone → train head → optionally unfreeze backbone → fine-tune with low lr.

### 💬 Interview Questions & Answers

**Q: When would you NOT use transfer learning?**
**A:** (1) When the target domain is radically different from the source (e.g., satellite radar vs. ImageNet). (2) When you have massive amounts of target-domain data (training from scratch may learn better domain-specific features). (3) When computational cost of loading/initializing a pretrained model isn't justified for a simple task. (4) When fairness concerns exist (pretrained models may carry biases).

**Q: What is domain shift and how does it affect transfer learning?**
**A:** Domain shift is the difference in data distributions between source (pretraining) and target (your) domains. Example: ImageNet photos vs. medical X-rays — different lighting, textures, and content. Transfer learning performs poorly under severe domain shift because the pretrained features don't match the target data. Mitigations: domain adaptation, fine-tuning more layers, or pretraining on a closer domain.

**Q: Explain the concept of catastrophic forgetting.**
**A:** When a pretrained model is fine-tuned on new data, it can lose the knowledge it gained during pretraining. This happens when: (1) learning rate is too high (overwrites weights aggressively), (2) new dataset is very different from pretraining data, (3) too many epochs on small data. Solutions: low learning rate, freeze early layers, use replay/regularization techniques, gradual unfreezing.

### 💻 Code Snippet

```python
import torch
import torch.nn as nn
from torchvision import models

# Load pretrained ResNet-18
model = models.resnet18(pretrained=True)

# Strategy 1: Feature Extraction — freeze all layers
for param in model.parameters():
    param.requires_grad = False

# Replace final layer for new task (e.g., 5 classes)
model.fc = nn.Linear(512, 5)

# Strategy 2: Fine-tuning — unfreeze last few layers
for param in model.layer4.parameters():
    param.requires_grad = True

# Different learning rates for different parts
optimizer = torch.optim.Adam([
    {'params': model.layer4.parameters(), 'lr': 1e-4},
    {'params': model.fc.parameters(), 'lr': 1e-3},
])

# Only trainable parameters get gradients
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")
```

---

## Quick Reference: Phase 3 Key Formulas

```
Output size:    (W - K + 2P) / S + 1
Parameters:     K × K × C_in × C_out + C_out (per filter)
Receptive field: grows by K-1 per layer (stacking 3×3 doubles it each layer)
Pooling:        2×2 max pool → halves spatial dimensions
GAP:            H×W feature map → 1 value per channel
Transfer:       Freeze backbone, train new head, then optionally fine-tune
```

---

*Each section follows: Analogy → Concept → Diagram → Misconceptions → Quiz → Interview Answers → Code*
