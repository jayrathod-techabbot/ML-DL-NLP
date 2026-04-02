# Phase 7 — Specialized Architectures

> **Goal:** Understand architectures built for non-standard data or tasks.



---

## Topic Structure

```
┌─────────────────────────────────────────────────────────────┐
│  TOPIC 7.x — Topic Name                                     │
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

- [7.1 Graph Neural Networks (GNN)](#71-graph-neural-networks-gnn)
- [7.2 Vision Transformers (ViT)](#72-vision-transformers-vit)
- [7.3 U-Net](#73-u-net)
- [7.4 Deep Reinforcement Learning (DRL)](#74-deep-reinforcement-learning-drl)

---

<a name="71-graph-neural-networks-gnn"></a>
## 7.1 Graph Neural Networks (GNN)

### 🧠 Real-World Analogy
In social networks, you are influenced by your friends, who are influenced by their friends. GNNs propagate information along edges, just like rumors spread through a social network.

### 📖 Concept Deep-Dive

```
Graph: G = (Nodes V, Edges E)

  Node: person, atom, webpage
  Edge: friendship, bond, hyperlink

  ○─────○
  │    /│
  │   / │
  ○──○  ○  ← A graph (cannot be handled by CNN or RNN)

GNN Message Passing:
  For each node v, at each layer:
    Aggregate messages from neighbors N(v)
    Update own representation

  h_v^(l+1) = UPDATE(h_v^(l), AGGREGATE({h_u^(l) : u ∈ N(v)}))

  After L layers: each node knows about its L-hop neighborhood
```

### 🖼️ Diagram

```
Message Passing (2-layer GNN):

Layer 0 (input features):
  A(1.2) ──── B(0.5)
   │ \         │
   │  \        │
  C(2.1) ─── D(0.8) ─── E(1.5)

Layer 1 (1-hop neighborhood):
  A knows about: B, C, D (neighbors)
  D knows about: A, B, C, E (neighbors)

Layer 2 (2-hop neighborhood):
  A knows about: B, C, D, E (B→E, D→E, etc.)
  Each node has a representation of its 2-hop neighborhood

Applications:
  ○ Molecular property prediction (drug discovery)
  ○ Recommendation systems (user-item graphs)
  ○ Social network analysis
  ○ Knowledge graph reasoning
  ○ Traffic prediction
```

### ⚠️ Common Misconceptions
- **"GNNs are just CNNs on graphs"** — graphs have irregular structure (no grid), requiring different aggregation methods
- **"Deeper GNNs are always better"** — over-smoothing: after many layers, all node representations converge to the same vector

### 📝 Quiz (7 MCQs)

1. **What is "message passing" in a GNN?**
   **Answer:** Nodes exchange and aggregate information with their neighbors at each layer.

2. **After L layers, what information does each node's representation capture?**
   **Answer:** Its L-hop neighborhood — information from all nodes within L edges.

3. **Name two real-world applications of GNNs.**
   **Answer:** Drug discovery (molecular property prediction), recommendation systems (user-item graphs), traffic prediction, knowledge graph reasoning.

4. **What is the over-smoothing problem in deep GNNs?**
   **Answer:** After many layers, all node representations become similar (indistinguishable) because information from the entire graph is averaged.

5. **What is a Graph Convolutional Network (GCN)?**
   **Answer:** A GNN that aggregates neighbor features using normalized adjacency matrix: H^(l+1) = σ(D̃⁻¹ÃD̃⁻¹H^(l)W^(l)).

6. **What is the difference between node-level and graph-level tasks?**
   **Answer:** Node-level: predict property of each node (e.g., user classification). Graph-level: predict property of the entire graph (e.g., molecule toxicity).

7. **What is the adjacency matrix in a graph?**
   **Answer:** A matrix where A[i][j] = 1 if there's an edge between nodes i and j, 0 otherwise. Defines the graph structure.

### 💬 Interview Questions & Answers

**Q: What is the difference between GCN, GAT, and GraphSAGE?**
**A:** **GCN**: fixed aggregation — each neighbor contributes equally (weighted by degree). Simple but not adaptive. **GAT** (Graph Attention Network): attention-based aggregation — learns to weight neighbors differently based on their features. More expressive. **GraphSAGE**: samples and aggregates fixed-size neighborhoods — works for inductive learning (new nodes/graphs at test time). GCN is transductive (needs full graph at training).

**Q: What is the over-smoothing problem in deep GNNs?**
**A:** As you add more GNN layers, each node's representation averages over an increasingly large neighborhood. After L layers (L = graph diameter), every node has seen the entire graph, and all representations converge to the same vector. This is like blurring an image until it's a single color. Solutions: skip connections (like ResNet), normalization, dropEdge, JK-Net (jumping knowledge).

**Q: How would you handle heterogeneous graphs (multiple node/edge types)?**
**A:** Use heterogeneous GNNs: (1) separate weight matrices per edge type, (2) different aggregation for each relation type, (3) meta-path based methods (HAN). Example: knowledge graph with entities (person, city) and relations (born_in, lives_in). Each relation type has its own transformation before aggregation.

### 💻 Code Snippet

```python
import numpy as np

def gcn_layer(adj, features, W):
    """Simple GCN layer"""
    # Normalize adjacency: D^-1/2 * A * D^-1/2
    deg = adj.sum(axis=1)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(deg + 1e-8))
    adj_norm = D_inv_sqrt @ adj @ D_inv_sqrt

    # Message passing + linear transformation
    agg = adj_norm @ features  # aggregate neighbors
    return np.maximum(0, agg @ W)  # linear + ReLU

# Example: 5 nodes, 4 features, output 8 features
adj = np.array([
    [0,1,1,0,0],[1,0,1,1,0],[1,1,0,1,1],[0,1,1,0,1],[0,0,1,1,0]
])
features = np.random.randn(5, 4)
W = np.random.randn(4, 8) * 0.01
out = gcn_layer(adj, features, W)
print(f"Nodes: {features.shape[0]}, Features: {features.shape[1]}→{out.shape[1]}")
```

---

<a name="72-vision-transformers-vit"></a>
## 7.2 Vision Transformers (ViT)

### 🧠 Real-World Analogy
Take an image. Cut it into equal-sized puzzle pieces. Treat each piece as a "word" and feed them all into a Transformer. Self-attention figures out which pieces relate to each other.

### 📖 Concept Deep-Dive

```
Image: 224×224 pixels    Patch size: 16×16

Number of patches: (224/16)² = 14×14 = 196 patches

Each patch → flatten → linear projection → "patch embedding" (like a word embedding)

Add [CLS] token (learnable classification token)
Add positional embeddings

Feed sequence of 197 tokens (196 patches + CLS) into standard Transformer
```

### 🖼️ Diagram

```
ViT Architecture:

  [CLS] [P₁] [P₂] [P₃] ... [P₁₉₆]
    ↓     ↓    ↓    ↓          ↓
  [ Transformer Encoder × 12 layers ]
    ↓
  [CLS] output → Classification head

ViT vs CNN:
  CNN: builds local → global (inductive bias: locality)
  ViT: global attention from layer 1 (no inductive bias — needs more data)
  ViT outperforms CNN at very large scale (JFT-300M, ImageNet-21k)

Patch Embedding:
  ┌──────────────────────┐
  │ P₁  P₂  P₃  P₄     │    Each 16×16 patch
  │ P₅  P₆  P₇  P₈     │    → flatten (768 values)
  │ P₉  P₁₀ P₁₁ P₁₂    │    → linear projection
  │ P₁₃ P₁₄ P₁₅ P₁₆    │    → patch token (like word)
  └──────────────────────┘
```

### ⚠️ Common Misconceptions
- **"ViT is always better than CNN"** — ViT needs much more data. On small datasets, CNN wins. ViT shines at ImageNet-21k+ scale.
- **"ViT has no convolution"** — the patch embedding is essentially a strided convolution.

### 📝 Quiz (7 MCQs)

1. **What is a "patch" in ViT?**
   **Answer:** A fixed-size square region of the image, treated as a single token. A 224×224 image with 16×16 patches gives 196 patches.

2. **What is the [CLS] token and how is it used?**
   **Answer:** A special learnable token prepended to the sequence. Its final hidden state after the Transformer is used as the image representation for classification.

3. **Why does ViT need more data than CNN?**
   **Answer:** No inductive bias for locality — ViT must learn spatial relationships from scratch. CNNs have locality built in (small filters).

4. **What is DeiT?**
   **Answer:** Data-efficient Image Transformer — trains ViT on ImageNet-1k (not 21k) using knowledge distillation from a CNN teacher and strong data augmentation.

5. **How do Swin Transformers introduce locality?**
   **Answer:** Window-based self-attention — attention is computed within local windows, then shifted to create cross-window connections. This reduces complexity from O(n²) to O(n).

6. **Patch size 16×16 on a 224×224 image gives how many patches?**
   **Answer:** (224/16)² = 14² = 196 patches.

7. **When would you choose ViT over CNN today?**
   **Answer:** When you have large-scale data (or pretrained ViT weights), need global context from early layers, or are working on tasks where attention patterns are useful for interpretability.

### 💬 Interview Questions & Answers

**Q: What is DeiT and how does it enable ViT to train on smaller datasets?**
**A:** DeiT (Data-efficient Image Transformer) trains ViT on ImageNet-1k (1.2M images) without the massive JFT-300M dataset. Key techniques: (1) strong data augmentation (RandAugment, Mixup, CutMix), (2) knowledge distillation — a CNN teacher guides the ViT student via a distillation token, (3) careful regularization. DeiT matches ViT performance with 30× less training data.

**Q: How do Swin Transformers introduce locality into the ViT design?**
**A:** Swin computes self-attention within local windows (e.g., 7×7 patches) instead of globally. This: (1) reduces complexity from O(n²) to O(n·w²) where w is window size, (2) introduces locality bias (nearby patches interact first), (3) builds hierarchy by merging patches at each stage (like CNN feature maps). Shifted windows in alternating layers enable cross-window information flow. This makes Swin work like a CNN with attention.

**Q: When would you choose ViT over a CNN today?**
**A:** Choose ViT when: (1) pretrained weights are available (ViT-L/14, etc.), (2) the task benefits from global context (medical imaging, satellite), (3) you have sufficient data or use strong augmentation/distillation, (4) interpretability via attention maps is important. Choose CNN when: (1) limited data, (2) need fast inference on edge devices, (3) task has strong local structure. In practice, ConvNeXt (modernized CNN) and Swin (hierarchical ViT) are competitive.

### 💻 Code Snippet

```python
import numpy as np

def image_to_patches(image, patch_size):
    """Split image into patches"""
    h, w, c = image.shape
    n_patches = (h // patch_size) * (w // patch_size)
    patches = image.reshape(
        h // patch_size, patch_size,
        w // patch_size, patch_size, c
    ).swapaxes(1, 2).reshape(n_patches, -1)
    return patches

# Example: 224x224x3 image, 16x16 patches
image = np.random.randn(224, 224, 3)
patches = image_to_patches(image, 16)
print(f"Patches: {patches.shape}")  # (196, 768)
# Each patch: 16×16×3 = 768 values → linear projection → token embedding

# Add [CLS] token
cls_token = np.random.randn(1, 768)
tokens = np.concatenate([cls_token, patches], axis=0)
print(f"Sequence with CLS: {tokens.shape}")  # (197, 768)
# Feed this sequence into a standard Transformer encoder
```

---

<a name="73-u-net"></a>
## 7.3 U-Net

### 🧠 Real-World Analogy
Zoom out from the photo to understand context (encoder). Then zoom back in with context to label every pixel precisely (decoder). The "skip connections" let the decoder see the original fine details it needs.

### 📖 Concept Deep-Dive

```
U-Net Architecture (named for its U shape):

  Input image
      │
  ┌───▼───┐
  │Encoder│  → 64 feature maps          ────────────────────┐
  │(down) │  → 128                ─────────────────┐        │ skip connections
  │       │  → 256          ────────────────┐      │        │ (copy & concat)
  │       │  → 512    ─────────────┐        │      │        │
  └───────┘       ↓               │        │      │        │
               Bottleneck         │        │      │        │
  ┌───────┐       ↑               │        │      │        │
  │Decoder│  ← 512 + 512   ───────┘        │      │        │
  │(up)   │  ← 256 + 256           ────────┘      │        │
  │       │  ← 128 + 128                  ─────────┘        │
  │       │  ← 64  + 64                              ────────┘
  └───────┘
      │
  Output: pixel-wise segmentation mask (same size as input)
```

### 🖼️ Diagram

```
Skip Connection Detail:

  Encoder (high-res, low-level features):  ┌──── skip ────┐
  Decoder (low-res, high-level features):  │               │
                                            ▼               ▼
  [Conv → BN → ReLU → Conv → BN] → upsample → [concat with skip] → [Conv]

  Without skip: decoder only sees compressed bottleneck → blurry output
  With skip: decoder sees both high-level context AND low-level details → sharp output

Applications:
  ○ Medical image segmentation (tumors, cells, organs)
  ○ Satellite image analysis
  ○ Autonomous driving (road segmentation)
  ○ Diffusion models (the denoising UNet is this architecture!)
```

### ⚠️ Common Misconceptions
- **"U-Net is only for medical images"** — it's used in diffusion models, satellite imagery, and many pixel-level prediction tasks
- **"Skip connections are optional"** — without them, U-Net degrades to a simple autoencoder (blurry outputs)

### 📝 Quiz (7 MCQs)

1. **What are skip connections in U-Net used for?**
   **Answer:** Pass fine-grained spatial details from encoder to decoder, preserving spatial precision for pixel-level predictions.

2. **What does U-Net output?**
   **Answer:** A segmentation mask — a prediction for every pixel in the input image (same spatial resolution).

3. **Why is U-Net shaped like a "U"?**
   **Answer:** Symmetric encoder (downsampling) and decoder (upsampling) paths create a U-shape when drawn.

4. **What is semantic segmentation?**
   **Answer:** Assigning a class label to every pixel (e.g., "road", "car", "sky"). No distinction between individual objects of the same class.

5. **What is instance segmentation?**
   **Answer:** Semantic segmentation + distinguishing individual objects. "Car 1" vs "Car 2" get different masks.

6. **Why is U-Net used as the backbone in diffusion models?**
   **Answer:** UNet's encoder-decoder with skip connections is ideal for denoising: encoder captures context, skip connections preserve spatial details needed for pixel-level noise prediction.

7. **How does U-Net differ from a standard encoder-decoder autoencoder?**
   **Answer:** U-Net has skip connections that concatenate encoder features with decoder features at each resolution. Autoencoders don't — the bottleneck is the only information path.

### 💬 Interview Questions & Answers

**Q: How does U-Net differ from a standard encoder-decoder autoencoder?**
**A:** The key difference is skip connections. In a standard autoencoder, all information must pass through the bottleneck — fine details are lost. U-Net copies feature maps from each encoder level and concatenates them with the corresponding decoder level. This gives the decoder both high-level semantic information (from the bottleneck) and low-level spatial details (from skip connections), producing much sharper outputs.

**Q: What is instance segmentation vs. semantic segmentation?**
**A:** Semantic segmentation assigns a class to each pixel — all cars are labeled "car." Instance segmentation distinguishes individual objects — Car #1 and Car #2 get separate masks. Instance segmentation requires additional mechanisms (e.g., Mask R-CNN adds a mask head to object detection). U-Net typically does semantic segmentation.

**Q: Why is U-Net used as the backbone in diffusion models?**
**A:** The denoising task is pixel-level: given a noisy image, predict the noise at each position. U-Net is ideal because: (1) the encoder captures global context (what kind of image this is), (2) skip connections preserve spatial details (where exactly to denoise), (3) the symmetric structure maps noisy image → noise prediction at the same resolution, (4) attention layers can be inserted at bottleneck for text conditioning.

### 💻 Code Snippet

```python
import numpy as np

def upsample(x, scale=2):
    """Simple nearest-neighbor upsampling"""
    return np.repeat(np.repeat(x, scale, axis=0), scale, axis=1)

def concatenate_along_channels(a, b):
    """Simulate skip connection: concat encoder and decoder features"""
    return np.concatenate([a, b], axis=-1)

# Simplified U-Net flow (conceptual)
# Encoder path:
#   x64 = conv3x3(input, 64 filters)     # 256×256×64
#   x128 = conv3x3(pool(x64), 128)       # 128×128×128
#   x256 = conv3x3(pool(x128), 256)      # 64×64×256
#
# Bottleneck:
#   x512 = conv3x3(pool(x256), 512)      # 32×32×512
#
# Decoder path with skip connections:
#   d256 = upsample(x512)                # 64×64×512
#   d256 = concat(d256, x256)            # 64×64×(512+256)  ← skip!
#   d256 = conv3x3(d256, 256)            # 64×64×256
#
#   d128 = upsample(d256)                # 128×128×256
#   d128 = concat(d128, x128)            # 128×128×(256+128) ← skip!
#   d128 = conv3x3(d128, 128)
#
#   output = conv1x1(d64, num_classes)   # 256×256×num_classes

print("U-Net: Encoder (down) → Bottleneck → Decoder (up) + Skip Connections")
```

---

<a name="74-deep-reinforcement-learning-drl"></a>
## 7.4 Deep Reinforcement Learning (DRL)

### 🧠 Real-World Analogy
Training a dog with rewards and punishments. The dog (agent) tries actions, gets a treat (reward) or a scolding (penalty), and gradually learns which actions lead to the most treats. No one tells it the rules — it figures them out.

### 📖 Concept Deep-Dive

```
Reinforcement Learning Framework:

  Environment ──(state sₜ)──► Agent
       ↑                         │
  (reward rₜ)              (action aₜ)
       └─────────────────────────┘

  Goal: learn policy π(a|s) that maximizes cumulative reward

Deep Q-Network (DQN):
  Q(s, a) = expected future reward for taking action a in state s
  Use a neural network to approximate Q (instead of lookup table)

  Input: game screen (pixels)
  Output: Q-value for each possible action [left, right, fire, ...]
  Training: Bellman equation as loss

                 s → [CNN → FC layers] → [Q(s, left), Q(s, right), Q(s, fire)]
                                           choose action with max Q
```

### 🖼️ Diagram

```
RL Agent-Environment Loop:

  ┌─────────────┐
  │ Environment  │
  │              │─── state sₜ ──────────────────┐
  │              │                                 ▼
  │              │                          ┌───────────┐
  │              │◀── action aₜ ────────────│   Agent   │
  │              │                           │ (learns   │
  │              │─── reward rₜ ────────────▶│  policy)  │
  │              │                           └───────────┘
  └─────────────┘

Policy Gradient (PPO):
  Don't learn Q — directly learn policy π(a|s)
  π outputs probability distribution over actions
  Update: increase probability of actions that led to high reward

  Used in: robotics, ChatGPT's RLHF alignment stage

Famous Results:
  DQN:      Atari games at superhuman level (DeepMind, 2013)
  AlphaGo:  Beat world Go champion (2016)
  AlphaFold: Protein structure prediction (2020)
  PPO:      RLHF for ChatGPT alignment
```

### ⚠️ Common Misconceptions
- **"RL always needs a reward function"** — inverse RL and reward learning can infer rewards from demonstrations
- **"RL is only for games"** — RL is used in robotics, recommendation systems, LLM alignment (RLHF), chip design

### 📝 Quiz (7 MCQs)

1. **What is a "reward" in reinforcement learning?**
   **Answer:** A scalar signal from the environment indicating how good an action was. The agent's goal is to maximize cumulative reward.

2. **What does DQN use a neural network for?**
   **Answer:** Approximating the Q-function — the expected future reward for each action in each state.

3. **What is the policy in RL?**
   **Answer:** The function π(a|s) that maps states to actions (or action probabilities). It's what the agent learns.

4. **What is the exploration-exploitation tradeoff?**
   **Answer:** Exploration: trying new actions to discover better strategies. Exploitation: using known good actions to maximize reward. Balancing both is critical.

5. **What is Q-learning?**
   **Answer:** Learning Q(s,a) — the expected cumulative reward for taking action a in state s, then following the optimal policy. Uses the Bellman equation: Q(s,a) = r + γ·max_a' Q(s',a').

6. **What is the difference between model-based and model-free RL?**
   **Answer:** Model-based: learns a model of the environment (transition dynamics), plans using it. Model-free: learns directly from experience without modeling the environment.

7. **How is RLHF used in LLMs like ChatGPT?**
   **Answer:** Step 1: SFT (supervised fine-tuning on human demonstrations). Step 2: Train reward model from human preference pairs (A vs B). Step 3: Optimize LLM with PPO using the reward model as signal. Result: LLM outputs that align with human preferences.

### 💬 Interview Questions & Answers

**Q: What is the exploration-exploitation tradeoff?**
**A:** Exploration means trying unknown actions to potentially discover better strategies. Exploitation means using known actions that yield high reward. Too much exploration → wastes time on bad actions. Too much exploitation → misses better strategies. Solutions: ε-greedy (explore with probability ε), UCB (upper confidence bounds), Thompson sampling. In DQN, ε starts high (explore) and decays over training.

**Q: What is the difference between model-based and model-free RL?**
**A:** Model-based: learns a model of how the environment works (transitions, rewards), then plans ahead using that model. More sample-efficient but model errors compound. Model-free: learns value functions or policies directly from experience, without modeling the environment. Simpler but needs more samples. Examples: model-based (AlphaZero uses MCTS), model-free (DQN, PPO).

**Q: How is RLHF (Reinforcement Learning from Human Feedback) used in LLMs like ChatGPT?**
**A:** Three-stage process: (1) **SFT**: fine-tune on human-written demonstrations of desired behavior. (2) **Reward Model**: collect human preference data (which of two outputs is better), train a reward model to predict human preference scores. (3) **PPO**: optimize the LLM using PPO to maximize the reward model's score, with a KL constraint to prevent diverging too far from SFT. This aligns the LLM with nuanced human preferences that can't be captured by a simple loss function.

### 💻 Code Snippet

```python
import numpy as np

class SimpleQLearning:
    def __init__(self, n_states, n_actions, lr=0.1, gamma=0.99, epsilon=0.1):
        self.q_table = np.zeros((n_states, n_actions))
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon

    def choose_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.q_table.shape[1])  # explore
        return np.argmax(self.q_table[state])  # exploit

    def update(self, state, action, reward, next_state):
        best_next = np.max(self.q_table[next_state])
        target = reward + self.gamma * best_next
        self.q_table[state, action] += self.lr * (target - self.q_table[state, action])

# Simple grid world
agent = SimpleQLearning(n_states=16, n_actions=4)
for episode in range(1000):
    state = np.random.randint(16)
    for step in range(50):
        action = agent.choose_action(state)
        next_state = (state + action) % 16
        reward = 1.0 if next_state == 15 else -0.01
        agent.update(state, action, reward, next_state)
        state = next_state

print(f"Learned Q-values for state 14: {agent.q_table[14].round(2)}")
```

---

## Quick Reference: Phase 7 Key Formulas

```
GNN:            h_v^(l+1) = UPDATE(h_v^(l), AGGREGATE({h_u : u ∈ N(v)}))
GCN:            H^(l+1) = σ(D̃⁻¹ÃD̃⁻¹H^(l)W^(l))
ViT:            patches → embed → [CLS|P₁|P₂|...|Pₙ] → Transformer
U-Net:          Encoder (down) → Bottleneck → Decoder (up) + Skip Connections
DQN:            Q(s,a) = r + γ·max_a' Q(s',a')  (Bellman equation)
Policy Gradient: ∇J = E[∇log π(a|s) · Q(s,a)]
RLHF:           SFT → Reward Model → PPO optimization
```

---

*Each section follows: Analogy → Concept → Diagram → Misconceptions → Quiz → Interview Answers → Code*
