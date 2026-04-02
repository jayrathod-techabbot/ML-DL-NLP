# Phase 5 — Attention & Transformers

> **Goal:** Understand the mechanism that powers all modern large language models.



---

## Topic Structure

```
┌─────────────────────────────────────────────────────────────┐
│  TOPIC 5.x — Topic Name                                     │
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

- [5.1 Attention Mechanism](#51-attention-mechanism)
- [5.2 Self-Attention & Q / K / V](#52-self-attention--q--k--v)
- [5.3 Multi-Head Attention](#53-multi-head-attention)
- [5.4 Positional Encoding](#54-positional-encoding)
- [5.5 The Transformer Architecture](#55-the-transformer-architecture)
- [5.6 BERT, GPT & the Language Model Family](#56-bert-gpt--the-language-model-family)

---

<a name="51-attention-mechanism"></a>
## 5.1 Attention Mechanism

### 🧠 Real-World Analogy
Reading a sentence to answer a question. You don't re-read every word equally — you focus (attend) on the relevant words. Attention teaches the model to do the same.

### 📖 Concept Deep-Dive

```
Without Attention (Seq2Seq RNN):
  Input → [Encoder RNN] → single context vector → [Decoder RNN] → Output
                          ↑
                          Bottleneck! All info crammed into one vector

With Attention:
  Input → [Encoder RNN] → ALL hidden states h₁, h₂, ..., hₙ
                                                    ↓
  Decoder looks at ALL encoder states and assigns attention weights:
    α₁=0.05, α₂=0.60, α₃=0.30, α₄=0.05   (sum = 1.0)
    Context = α₁·h₁ + α₂·h₂ + α₃·h₃ + α₄·h₄  (weighted sum)

  "When translating 'Paris', pay most attention to the encoder's 'Paris' token"
```

**Key insight:** Attention removes the information bottleneck. The decoder can look at any part of the input, dynamically, for each output word.

### 🖼️ Diagram

```
Encoder-Decoder WITHOUT Attention:

  "The cat sat on the mat"
        ↓
  [Encoder RNN] → [context vector: fixed size]
        ↓                 ↓
                  "Le chat était sur le tapis"
  All information compressed into ONE vector!

Encoder-Decoder WITH Attention:

  h₁  h₂  h₃  h₄  h₅  h₆   ← all encoder hidden states
  │   │   │   │   │   │
  │   │   │   │   │   │
  ▼   ▼   ▼   ▼   ▼   ▼
  [Attention: weighted combination] → context → Decoder → "chat"
                 ↑
          α = [0.05, 0.60, 0.10, 0.05, 0.10, 0.10]
          "cat" gets highest weight → focused context
```

### ⚠️ Common Misconceptions
- **"Attention replaces the encoder"** — attention is a mechanism that operates ON TOP of encoder outputs
- **"Attention weights are always interpretable"** — they're learned, not always semantically meaningful

### 📝 Quiz (7 MCQs)

1. **What problem does attention solve in encoder-decoder RNNs?**
   **Answer:** The information bottleneck — all input information compressed into a single fixed-size context vector.

2. **What do attention weights sum to?**
   **Answer:** 1.0 — they form a probability distribution (after softmax).

3. **What is the context vector?**
   **Answer:** A weighted sum of all encoder hidden states, where the weights (attention) determine how much each input position contributes.

4. **In Bahdanau attention, the alignment score is computed using:**
   *(A) Dot product (B) Learned feed-forward network (C) Cosine similarity (D) Random assignment*
   **Answer:** (B) — A small neural network that takes decoder state and encoder state as input.

5. **What is the difference between Bahdanau and Luong attention?**
   **Answer:** Bahdanau (additive): uses a learned feed-forward network for scoring. Luong (multiplicative): uses dot product or general bilinear scoring. Luong is simpler and faster.

6. **Attention reduces the complexity of the decoder from:**
   *(A) O(n) to O(1) (B) Having to compress all info into one vector to accessing any position directly (C) O(n²) to O(n) (D) Nothing changes*
   **Answer:** (B) — The decoder can directly access any encoder state, not just a compressed summary.

7. **What is "hard" vs "soft" attention?**
   **Answer:** Soft attention: weighted average of all positions (differentiable). Hard attention: selects one position (non-differentiable, needs reinforcement learning).

### 💬 Interview Questions & Answers

**Q: What is the difference between soft attention and hard attention?**
**A:** Soft attention computes a weighted average over all positions — every position contributes (though some may contribute very little). It's fully differentiable and trained with backpropagation. Hard attention selects exactly one position (like argmax) — it's not differentiable and requires reinforcement learning (REINFORCE) or straight-through estimators for training. Soft attention is far more common because it's easier to train.

**Q: How does attention enable parallelization unlike RNNs?**
**A:** Attention computes relationships between ALL positions simultaneously — it's just matrix multiplication. In an RNN, step t depends on step t-1, so computation must be sequential. Attention: score matrix for all pairs can be computed in one matrix operation. This is why Transformers (which use attention instead of recurrence) train much faster on GPUs.

**Q: Where does attention appear outside of NLP (e.g., in vision)?**
**A:** (1) Vision Transformers (ViT) — apply self-attention to image patches. (2) Object detection — attention mechanisms in DETR for matching detections to objects. (3) Image captioning — attend to relevant image regions when generating each word. (4) Speech recognition — attend to relevant audio frames. (5) Graph Neural Networks — attention over neighbor nodes (GAT).

### 💻 Code Snippet

```python
import numpy as np

def attention_score(decoder_state, encoder_states):
    """Compute attention weights using dot product"""
    scores = encoder_states @ decoder_state  # dot product
    weights = np.exp(scores) / np.sum(np.exp(scores))  # softmax
    return weights

def compute_context(weights, encoder_states):
    """Weighted sum of encoder states"""
    return weights @ encoder_states

# Example
encoder_states = np.random.randn(5, 64)  # 5 time steps, 64-dim
decoder_state = np.random.randn(64)       # current decoder state
weights = attention_score(decoder_state, encoder_states)
context = compute_context(weights, encoder_states)
print(f"Attention weights: {weights.round(2)}")  # sum to 1
print(f"Context shape: {context.shape}")          # (64,)
```

---

<a name="52-self-attention--q--k--v"></a>
## 5.2 Self-Attention & Q / K / V

### 🧠 Real-World Analogy
Every word in a sentence interviews every other word: "How relevant are you to understanding me?" Queries are the questions, Keys are the labels, Values are the actual content.

### 📖 Concept Deep-Dive

```
Each token x gets three vectors (learned projections):
  Q = x · Wq    (Query:  "What am I looking for?")
  K = x · Wk    (Key:    "What do I contain?")
  V = x · Wv    (Value:  "What do I actually offer?")

Attention score between token i and token j:
  score(i,j) = Qᵢ · Kⱼ  /  √dₖ     (dot product, scaled)
```

### 🖼️ Diagram

```
Self-Attention for "The cat sat on the mat":

  "sat" attends strongly to "cat" (subject) and "mat" (location)
  
  Attention Matrix:
        The   cat   sat   on   the   mat
  The  [0.9  0.0   0.0   0.0  0.8  0.0 ]
  cat  [0.1  0.8   0.4   0.0  0.0  0.0 ]
  sat  [0.0  0.6   0.0   0.2  0.0  0.6 ]  ← "sat" attends to "cat" and "mat"
  on   [0.0  0.0   0.3   0.7  0.0  0.0 ]
  the  [0.8  0.0   0.0   0.0  0.9  0.0 ]
  mat  [0.0  0.0   0.5   0.0  0.0  0.5 ]

Q·K·V Flow:
  Input x → [Linear Wq] → Q
          → [Linear Wk] → K
          → [Linear Wv] → V
  scores = Q @ K.T / √d_k
  weights = softmax(scores)
  output = weights @ V
```

### ⚠️ Common Misconceptions
- **"Q, K, V are the same as the input"** — they're learned linear projections, not the raw input
- **"Self-attention is the same as cross-attention"** — self-attention: Q, K, V from same sequence; cross-attention: Q from one sequence, K/V from another

### 📝 Quiz (7 MCQs)

1. **What is the purpose of dividing attention scores by √dₖ?**
   **Answer:** Prevent large dot products from pushing softmax into saturation, which would cause very small gradients.

2. **In Q·K·V attention, what does the Value vector represent?**
   **Answer:** The actual information/content to extract. Q determines WHAT to look for, K determines WHAT each position offers, V determines WHAT gets passed on.

3. **What is "self-attention" vs. regular attention?**
   **Answer:** Self-attention: Q, K, V all come from the same sequence (each token attends to all others in the same sequence). Cross-attention: Q from one sequence, K/V from a different sequence.

4. **The computational complexity of self-attention is:**
   *(A) O(n) (B) O(n²) (C) O(n log n) (D) O(1)*
   **Answer:** (B) — Every token attends to every other token: n queries × n keys = n² scores.

5. **What would happen without the √dₖ scaling?**
   **Answer:** Large dot products would cause softmax to produce near-one-hot distributions (very peaked), leading to vanishing gradients.

6. **The Query vector represents:**
   *(A) What information to provide (B) What to look for (C) The position (D) The output*
   **Answer:** (B) — The query is the question: "What am I looking for?"

7. **Self-attention is permutation invariant. What does this mean?**
   **Answer:** Without positional encoding, shuffling the input tokens produces the same output (just shuffled). The attention mechanism has no inherent sense of order.

### 💬 Interview Questions & Answers

**Q: Why is the scaling factor √dₖ important?**
**A:** For large dₖ, dot products grow in magnitude (variance scales with dₖ). Large values push softmax into saturation — outputs approach 0 or 1, and gradients vanish. Dividing by √dₖ keeps the dot product variance at 1 regardless of dimensionality, ensuring softmax operates in a well-conditioned regime.

**Q: What is cross-attention and where is it used?**
**A:** Cross-attention is when Q comes from one sequence and K, V come from a different sequence. Used in: (1) encoder-decoder Transformers — decoder Q attends to encoder K/V, (2) image-text models — text Q attends to image K/V, (3) Stable Diffusion — noise prediction attends to text embedding. It's the bridge between two modalities or representations.

**Q: Explain the computational complexity of self-attention (O(n²)) and why it matters.**
**A:** For sequence length n, each of n tokens computes attention with all n other tokens: n × n = n² operations. For n=1000, that's 1M attention computations per layer per head. This quadratic scaling is the main bottleneck of Transformers — it prevents processing very long sequences (documents, genomes) efficiently. Solutions: sparse attention, linear attention, FlashAttention (memory-efficient).

### 💻 Code Snippet

```python
import numpy as np

def self_attention(X, Wq, Wk, Wv, d_k):
    """
    X: (seq_len, d_model)
    Wq, Wk, Wv: (d_model, d_k)
    """
    Q = X @ Wq  # (seq_len, d_k)
    K = X @ Wk
    V = X @ Wv

    scores = Q @ K.T / np.sqrt(d_k)  # (seq_len, seq_len)
    weights = np.exp(scores) / np.exp(scores).sum(axis=-1, keepdims=True)
    output = weights @ V  # (seq_len, d_k)
    return output, weights

d_model, d_k, seq_len = 512, 64, 10
X = np.random.randn(seq_len, d_model)
Wq = np.random.randn(d_model, d_k) * 0.01
Wk = np.random.randn(d_model, d_k) * 0.01
Wv = np.random.randn(d_model, d_k) * 0.01
output, weights = self_attention(X, Wq, Wk, Wv, d_k)
print(f"Output: {output.shape}, Weights: {weights.shape}")
```

---

<a name="53-multi-head-attention"></a>
## 5.3 Multi-Head Attention

### 🧠 Real-World Analogy
A panel of judges at a talent show. Each judge focuses on a different aspect — singing, dancing, stage presence. Multi-head attention runs several "attention heads" in parallel, each focusing on different relationship types.

### 📖 Concept Deep-Dive

```
Single head: one Q, K, V projection → one attention pattern

Multi-head (h=8):
  head₁ = Attention(Q·W¹q, K·W¹k, V·W¹v)   → focuses on syntax
  head₂ = Attention(Q·W²q, K·W²k, V·W²v)   → focuses on coreference
  head₃ = Attention(Q·W³q, K·W³k, V·W³v)   → focuses on semantics
  ...
  head₈ = Attention(Q·W⁸q, K·W⁸k, V·W⁸v)

  MultiHead = Concat(head₁,...,head₈) · Wₒ

Each head learns a different "type of relationship" between tokens
Output is all heads concatenated then projected
```

### 🖼️ Diagram

```
Multi-Head Attention:

  Input
    │
    ├──► [Head 1: Q₁,K₁,V₁] → attn₁ → ┐
    ├──► [Head 2: Q₂,K₂,V₂] → attn₂ → ├─► [Concat] → [Wₒ] → Output
    ├──► [Head 3: Q₃,K₃,V₃] → attn₃ → ┤
    └──► [Head 8: Q₈,K₈,V₈] → attn₈ → ┘

  Computational trick: use ONE big Q,K,V projection, then split
  Q_total = X @ Wq  (d_model × d_model)
  Split Q_total into h heads of size d_k = d_model / h
```

### ⚠️ Common Misconceptions
- **"More heads is always better"** — diminishing returns; standard is 8-16 heads
- **"Each head is a separate model"** — they share input but have separate projection weights

### 📝 Quiz (6 MCQs)

1. **What does each attention head learn?**
   **Answer:** Different types of relationships between tokens — syntax, semantics, coreference, etc.

2. **How are outputs from multiple heads combined?**
   **Answer:** Concatenated then linearly projected: Concat(head₁,...,headₕ) @ Wₒ.

3. **Why use multiple heads instead of one big head?**
   **Answer:** Allows attending to multiple relationship types simultaneously. One head averages all relationships; multiple heads can specialize.

4. **If d_model=512 and h=8 heads, each head has dimension:**
   **Answer:** d_k = d_model / h = 512 / 8 = 64.

5. **The computational cost of multi-head vs single-head attention (same d_model):**
   **Answer:** Approximately the same — each head is d_k = d_model/h, so h heads of d_k cost ≈ one head of d_model.

6. **What is the role of Wₒ in multi-head attention?**
   **Answer:** The output projection — combines the concatenated head outputs back to d_model dimensions. Allows heads to interact.

### 💬 Interview Questions & Answers

**Q: What is the computational cost difference between 1 head of size d and h heads of size d/h?**
**A:** They're approximately the same! Single head: Q@K^T is O(n²·d). h heads: h × O(n²·d/h) = O(n²·d). The advantage isn't computational savings — it's representational: h heads can attend to h different relationship patterns simultaneously.

**Q: How do you interpret what different attention heads have learned?**
**A:** Research shows some heads specialize: (1) syntactic heads attend to grammatical relationships (subject-verb), (2) positional heads attend to adjacent tokens, (3) rare-token heads attend to infrequent words. You can visualize attention patterns per head. However, many heads are hard to interpret and may learn redundant or complementary representations.

**Q: What is the role of the output projection Wₒ?**
**A:** Wₒ projects the concatenated head outputs back to d_model dimensions. Without it, each head's output would be independent. Wₒ allows information mixing across heads — one head's syntax detection can influence another's semantics. It's a learnable linear combination of all head outputs.

### 💻 Code Snippet

```python
import numpy as np

def multi_head_attention(X, d_model=512, h=8):
    d_k = d_model // h
    seq_len = X.shape[0]

    # Single big projections
    Wq = np.random.randn(d_model, d_model) * 0.01
    Wk = np.random.randn(d_model, d_model) * 0.01
    Wv = np.random.randn(d_model, d_model) * 0.01
    Wo = np.random.randn(d_model, d_model) * 0.01

    Q = X @ Wq  # (seq, d_model)
    K = X @ Wk
    V = X @ Wv

    # Split into h heads
    Q_heads = Q.reshape(seq_len, h, d_k)
    K_heads = K.reshape(seq_len, h, d_k)
    V_heads = V.reshape(seq_len, h, d_k)

    heads = []
    for i in range(h):
        q, k, v = Q_heads[:, i], K_heads[:, i], V_heads[:, i]
        scores = q @ k.T / np.sqrt(d_k)
        weights = np.exp(scores) / np.exp(scores).sum(axis=-1, keepdims=True)
        heads.append(weights @ v)

    # Concat and project
    concat = np.concatenate(heads, axis=-1)  # (seq, d_model)
    output = concat @ Wo
    return output

X = np.random.randn(10, 512)
out = multi_head_attention(X)
print(f"Input: {X.shape} → Output: {out.shape}")  # (10,512) → (10,512)
```

---

<a name="54-positional-encoding"></a>
## 5.4 Positional Encoding

### 🧠 Real-World Analogy
Giving everyone a numbered wristband before a concert. Without it, the attention mechanism has no idea who sits where — order is invisible.

### 📖 Concept Deep-Dive

```
Problem: Self-attention is order-agnostic
  "dog bites man" and "man bites dog" → same attention scores without position info

Solution: Add a positional signal to each token embedding

Sinusoidal Encoding (original Transformer):
  PE(pos, 2i)   = sin(pos / 10000^(2i/d))
  PE(pos, 2i+1) = cos(pos / 10000^(2i/d))

  pos 1: [0.00,  1.00,  0.01,  1.00, ...]
  pos 2: [0.91,  0.42,  0.02,  1.00, ...]
  pos 3: [0.14, -0.99,  0.03,  1.00, ...]

  Each position gets a unique fingerprint of sine waves
  Model can compute relative distances from these fingerprints

Modern alternatives:
  Learned positional embeddings (BERT)
  Rotary Position Embedding / RoPE (LLaMA, GPT-NeoX)
  ALiBi (for length extrapolation)
```

### 🖼️ Diagram

```
Sinusoidal Positional Encoding:

  dim  │
  0    │ ∿∿∿∿∿∿∿∿∿∿  (high frequency — changes rapidly)
  1    │ ∿∿∿∿∿∿∿∿∿∿
  2    │ ∿∿∿∿∿∿∿      (medium frequency)
  3    │ ∿∿∿∿∿∿∿
  ...
  d-2  │ ∿∿∿          (low frequency — changes slowly)
  d-1  │ ∿∿∿
       └──────────────► position

  Each position = unique combination of sine waves
  Each dimension = different frequency

Adding to embedding:
  Final Input = Token Embedding + Positional Encoding
  [0.1, 0.3, ...] + [0.00, 1.00, ...] = [0.1, 1.3, ...]
```

### ⚠️ Common Misconceptions
- **"Positional encoding is learned in the original Transformer"** — the original uses fixed sinusoidal; BERT uses learned embeddings
- **"Sinusoidal PE can't handle longer sequences than training"** — it can extrapolate (theoretically), unlike learned PE

### 📝 Quiz (6 MCQs)

1. **Why does self-attention need positional encoding?**
   **Answer:** Self-attention is permutation invariant — it produces the same output regardless of token order. Positional encoding injects order information.

2. **What makes sinusoidal PE useful for long sequences?**
   **Answer:** Each position has a unique encoding for any length — no out-of-vocabulary issue. The model can theoretically extrapolate to longer sequences.

3. **What is a learned positional embedding?**
   **Answer:** A trainable lookup table: each position gets a learnable vector, trained end-to-end. Used in BERT. Limited to max training length.

4. **What is RoPE (Rotary Position Embedding)?**
   **Answer:** Encodes position by rotating the Q and K vectors in 2D subspaces. The rotation angle depends on position, so the dot product Q·K naturally encodes relative distance. Used in LLaMA, GPT-NeoX.

5. **What is ALiBi and why is it useful?**
   **Answer:** Adds a linear bias to attention scores proportional to distance: score(i,j) += -m·|i-j|. No extra parameters, naturally handles longer sequences than training.

6. **Without positional encoding, "cat bites dog" and "dog bites cat" would:**
   **Answer:** Produce identical attention patterns and (if embeddings were the same) identical outputs. The model can't distinguish word order.

### 💬 Interview Questions & Answers

**Q: What is RoPE and why is it preferred in modern LLMs?**
**A:** Rotary Position Embedding encodes position by rotating Q and K vectors in pairs of dimensions. The attention score between positions i and j depends only on their relative distance (i-j), not absolute positions. This: (1) naturally captures relative position, (2) has no extra learned parameters, (3) can extrapolate to slightly longer sequences, (4) degrades gracefully. LLaMA, Mistral, and most modern open-source LLMs use RoPE.

**Q: Why can't we just prepend position numbers as tokens?**
**A:** You could (e.g., input = ["1", "The", "2", "cat", "3", "sat"]), but: (1) it wastes sequence length, (2) the model has to learn the concept of "position" from data rather than getting a mathematical signal, (3) doesn't generalize well to unseen positions. Positional encoding adds a dense, continuous signal directly to the embedding.

**Q: What is the limitation of absolute positional encoding for long context?**
**Answer:** Absolute PE assigns each position a fixed encoding. If the model was trained on max_length=512, it has never seen position 512+ and doesn't know how to handle it. Learned PE is completely stuck. Sinusoidal PE can theoretically extrapolate but performance degrades. Relative methods (RoPE, ALiBi) handle this better because they encode distance, not absolute position.

### 💻 Code Snippet

```python
import numpy as np

def sinusoidal_encoding(max_len, d_model):
    pe = np.zeros((max_len, d_model))
    for pos in range(max_len):
        for i in range(0, d_model, 2):
            pe[pos, i] = np.sin(pos / 10000**(i/d_model))
            pe[pos, i+1] = np.cos(pos / 10000**(i/d_model))
    return pe

pe = sinusoidal_encoding(100, 512)
print(f"Positional encoding shape: {pe.shape}")  # (100, 512)

# Add to token embeddings
token_embeddings = np.random.randn(10, 512)
input_representation = token_embeddings + pe[:10]
print(f"Final input shape: {input_representation.shape}")  # (10, 512)
```

---

<a name="55-the-transformer-architecture"></a>
## 5.5 The Transformer Architecture

### 🧠 Real-World Analogy
Encoder = a careful reader who summarizes a document. Decoder = a writer who composes a response, checking the summary at each word.

### 📖 Concept Deep-Dive

```
Full Transformer (Encoder-Decoder for Translation):

ENCODER (N layers):                  DECODER (N layers):
┌────────────────────────┐           ┌────────────────────────────┐
│  Input Embeddings      │           │  Output Embeddings (shifted)│
│         +              │           │         +                   │
│  Positional Encoding   │           │  Positional Encoding        │
│         ↓              │           │         ↓                   │
│  ┌─────────────────┐   │           │  ┌───────────────────────┐  │
│  │ Multi-Head      │   │           │  │ Masked Multi-Head     │  │
│  │ Self-Attention  │   │           │  │ Self-Attention        │  │
│  └────────┬────────┘   │           │  └──────────┬────────────┘  │
│  ┌────────▼────────┐   │           │  ┌──────────▼────────────┐  │
│  │ Add & LayerNorm │   │           │  │ Add & LayerNorm       │  │
│  └────────┬────────┘   │           │  └──────────┬────────────┘  │
│  ┌────────▼────────┐   │           │  ┌──────────▼────────────┐  │
│  │ Feed Forward    │   │←─encoder─►│  │ Cross-Attention       │  │
│  └────────┬────────┘   │  output   │  │ (attends to encoder)  │  │
│  ┌────────▼────────┐   │           │  └──────────┬────────────┘  │
│  │ Add & LayerNorm │   │           │             ↓               │
│  └────────┬────────┘   │           │  Feed Forward + LayerNorm   │
│     ×N layers          │           └──────────────┬─────────────┘
└────────────────────────┘                  ×N layers ↓
                                Linear + Softmax → Output token
```

### 🖼️ Diagram

```
Encoder-only: BERT (understanding — classification, NER)
  Input → [Encoder × 12] → [CLS] → Classification

Decoder-only: GPT (generation — completion, chat)
  Input → [Decoder × 96] → Next token prediction

Encoder-Decoder: T5, BART (seq2seq — translation, summarization)
  Input → [Encoder × 12] → [Decoder × 12] → Output

Key Components per layer:
  1. Multi-Head Self-Attention
  2. Add & LayerNorm (residual connection)
  3. Feed-Forward Network (2 linear layers with activation)
  4. Add & LayerNorm (residual connection)

Feed-Forward: FFN(x) = W₂·ReLU(W₁·x + b₁) + b₂
  Typically: d_model → 4×d_model → d_model
```

### ⚠️ Common Misconceptions
- **"Transformers are only for NLP"** — they work for vision (ViT), audio (Whisper), multimodal, and more
- **"The Transformer replaced all RNNs"** — RNNs are still useful for streaming/online tasks where full sequence isn't available

### 📝 Quiz (7 MCQs)

1. **What does "masked" self-attention in the decoder prevent?**
   **Answer:** Looking at future tokens — ensures autoregressive (left-to-right) generation. Token t can only attend to tokens 1..t.

2. **What is the purpose of Add & LayerNorm?**
   **Answer:** Residual connection (add input to output) prevents vanishing gradients. LayerNorm stabilizes training by normalizing activations.

3. **What architecture type is GPT?**
   **Answer:** Decoder-only — uses masked self-attention for autoregressive text generation.

4. **The Feed-Forward Network in a Transformer typically expands to:**
   **Answer:** 4× the model dimension (e.g., 512 → 2048 → 512).

5. **Why is the Transformer parallelizable while the RNN is not?**
   **Answer:** Self-attention processes all positions simultaneously (matrix ops). RNN must process time steps sequentially (each depends on previous).

6. **What is the role of the Feed-Forward sublayer?**
   **Answer:** Provides per-position non-linear transformation. While attention mixes information across positions, FFN processes each position independently with non-linear capacity.

7. **Encoder-Decoder Transformers (T5) use cross-attention where:**
   **Answer:** Q comes from the decoder, K and V come from the encoder. The decoder attends to the encoder's representations.

### 💬 Interview Questions & Answers

**Q: Why is the Transformer parallelizable while the RNN is not?**
**A:** In an RNN, hₜ depends on hₜ₋₁, creating a sequential dependency — you must compute step 1 before step 2. In self-attention, all positions attend to all other positions simultaneously — it's just matrix multiplication (Q@K^T). There's no temporal dependency. This makes Transformers much faster to train on GPUs, which excel at parallel matrix operations.

**Q: What is the role of the Feed-Forward sublayer in a Transformer block?**
**A:** The FFN provides position-wise non-linear transformation. While attention mixes information across positions (which token attends to which), the FFN processes each position independently (same weights, applied to each token). It expands to 4×d_model, applies ReLU, then projects back. This gives the model capacity to process and transform the attended information. Some research suggests FFNs act as key-value memories.

**Q: Explain why Transformers have quadratic complexity in sequence length.**
**A:** Self-attention computes scores between every pair of positions: n tokens × n tokens = n² attention scores. For each layer, each head. For n=4096, that's 16M scores per head per layer. This makes long sequences expensive. Solutions: FlashAttention (memory-efficient), sparse attention (Longformer), linear attention (performers), sliding window (Mistral).

### 💻 Code Snippet

```python
import numpy as np

class TransformerBlock:
    def __init__(self, d_model, d_ff, h):
        self.d_model = d_model
        self.d_ff = d_ff
        self.h = h
        # Simplified: weights would be learned
        self.Wq = np.random.randn(d_model, d_model) * 0.01
        self.Wk = np.random.randn(d_model, d_model) * 0.01
        self.Wv = np.random.randn(d_model, d_model) * 0.01
        self.Wo = np.random.randn(d_model, d_model) * 0.01
        self.W1 = np.random.randn(d_model, d_ff) * 0.01
        self.W2 = np.random.randn(d_ff, d_model) * 0.01

    def layer_norm(self, x, eps=1e-6):
        mean = x.mean(axis=-1, keepdims=True)
        std = x.std(axis=-1, keepdims=True)
        return (x - mean) / (std + eps)

    def forward(self, x):
        # 1. Multi-Head Self-Attention
        Q, K, V = x @ self.Wq, x @ self.Wk, x @ self.Wv
        scores = Q @ K.T / np.sqrt(self.d_model // self.h)
        weights = np.exp(scores) / np.exp(scores).sum(axis=-1, keepdims=True)
        attn_out = weights @ V @ self.Wo

        # 2. Add & LayerNorm
        x = self.layer_norm(x + attn_out)

        # 3. Feed-Forward
        ff_out = np.maximum(0, x @ self.W1) @ self.W2  # ReLU FFN

        # 4. Add & LayerNorm
        x = self.layer_norm(x + ff_out)
        return x

block = TransformerBlock(d_model=512, d_ff=2048, h=8)
x = np.random.randn(10, 512)
out = block.forward(x)
print(f"Input: {x.shape} → Output: {out.shape}")  # (10,512)
```

---

<a name="56-bert-gpt--the-language-model-family"></a>
## 5.6 BERT, GPT & the Language Model Family

### 🧠 Real-World Analogy
BERT is a fill-in-the-blank reader ("The cat ___ on the mat"). GPT is a next-word predictor ("The cat sat ___"). Both learn language, but with opposite objectives.

### 📖 Concept Deep-Dive

```
BERT (Bidirectional Encoder Representations from Transformers):
  Architecture:  Encoder-only
  Pre-training:  Masked Language Model (MLM) + Next Sentence Prediction
  Input:  "The [MASK] sat on the mat"
  Task:   Predict [MASK] = "cat"
  Context:  FULL bidirectional — sees left AND right of every token
  Use:      Classification, NER, QA, Embeddings

GPT (Generative Pre-trained Transformer):
  Architecture:  Decoder-only
  Pre-training:  Causal Language Model (next-token prediction)
  Input:  "The cat sat"
  Task:   Predict next token = "on"
  Context:  Left-to-right only (can't peek ahead)
  Use:      Text generation, chat, completion
  GPT-1 → GPT-2 → GPT-3 (175B params) → GPT-4 (multimodal)

T5 (Text-to-Text Transfer Transformer):
  Everything as text-to-text:
  "summarize: [article]" → "[summary]"
  "translate English to French: Hello" → "Bonjour"
```

### 🖼️ Diagram

```
BERT vs GPT:

BERT (Encoder):                    GPT (Decoder):
  The  cat  [MASK]  on  the  mat    The  cat  sat
   ↓    ↓     ↓     ↓    ↓    ↓      ↓    ↓    ↓
  [←── bidirectional ──→]           [── left-to-right ──→]
   ↓    ↓     ↓     ↓    ↓    ↓      ↓    ↓    ↓
  Predict "cat" at [MASK]           Predict "on" next

Fine-tuning workflow:
  Pre-train on large corpus → Fine-tune on downstream task
  (unsupervised)              (supervised, small labeled data)

GPT scaling:
  GPT-1: 117M params
  GPT-2: 1.5B params
  GPT-3: 175B params
  GPT-4: ~1.8T params (rumored, multimodal)
```

### ⚠️ Common Misconceptions
- **"BERT and GPT are interchangeable"** — BERT for understanding, GPT for generation
- **"Larger models are always better"** — smaller fine-tuned models often beat large zero-shot models on specific tasks

### 📝 Quiz (7 MCQs)

1. **What pre-training objective does BERT use?**
   **Answer:** Masked Language Modeling — randomly mask 15% of tokens and predict them using bidirectional context.

2. **Why can GPT only attend to left context?**
   **Answer:** Causal masking — attention scores for future positions are set to -∞ before softmax, preventing information leakage during autoregressive generation.

3. **What type of architecture does T5 use?**
   **Answer:** Encoder-Decoder — encodes the input, then decodes the output autoregressively.

4. **BERT is best for:**
   *(A) Text generation (B) Understanding tasks — classification, NER, QA (C) Image processing (D) Speech recognition*
   **Answer:** (B) — BERT's bidirectional encoding is ideal for understanding full context.

5. **What is the [CLS] token in BERT?**
   **Answer:** A special token prepended to the input whose final hidden state is used as the aggregate representation for classification tasks.

6. **GPT scaling shows emergent abilities at:**
   *(A) 1M params (B) 10M params (C) ~100B+ params (D) Always present*
   **Answer:** (C) — Abilities like in-context learning, chain-of-thought reasoning emerge at large scale (~100B+ parameters).

7. **What is fine-tuning?**
   **Answer:** Taking a pre-trained model and training it further on a specific downstream task with labeled data, adapting the learned representations.

### 💬 Interview Questions & Answers

**Q: When would you use BERT vs. GPT for a downstream task?**
**A:** Use BERT (encoder) for understanding tasks: text classification, named entity recognition, question answering (extractive), semantic similarity, embeddings. BERT sees full context bidirectionally. Use GPT (decoder) for generation tasks: text completion, dialogue, summarization (abstractive), creative writing. GPT generates tokens autoregressively. For seq2seq tasks (translation), use T5/BART (encoder-decoder).

**Q: What is the difference between pre-training and fine-tuning?**
**A:** Pre-training: unsupervised learning on massive corpora (next-token prediction or masked language modeling). The model learns language structure, facts, and reasoning patterns. Takes enormous compute (thousands of GPUs for weeks). Fine-tuning: supervised training on a small labeled dataset for a specific task. Adapts the general language model to a particular use case. Takes much less compute (hours to days).

**Q: What is emergent behavior in large language models?**
**A:** Capabilities that appear suddenly at certain scale thresholds, not predictable from smaller models. Examples: in-context learning (GPT-3 can learn new tasks from a few examples in the prompt), chain-of-thought reasoning (step-by-step problem solving), instruction following, code generation. These abilities "emerge" at ~100B+ parameters and weren't explicitly trained.

### 💻 Code Snippet

```python
import numpy as np

def masked_language_model(tokens, mask_idx, vocab_size):
    """Simplified BERT-style MLM"""
    # Mask the token
    masked = tokens.copy()
    masked[mask_idx] = "[MASK]"
    # Model predicts original token from bidirectional context
    # (uses full sequence, left AND right)
    logits = np.random.randn(vocab_size)  # placeholder
    return masked, logits

def causal_mask(seq_len):
    """GPT-style causal attention mask"""
    mask = np.triu(np.ones((seq_len, seq_len)) * -np.inf, k=1)
    return mask

# Causal mask prevents attending to future tokens
mask = causal_mask(5)
print("Causal mask (can't see future):")
print(mask)
# [[  0, -inf, -inf, -inf, -inf],
#  [  0,   0, -inf, -inf, -inf],
#  [  0,   0,   0, -inf, -inf],
#  [  0,   0,   0,   0, -inf],
#  [  0,   0,   0,   0,   0]]
```

---

## Quick Reference: Phase 5 Key Formulas

```
Attention:       Attention(Q,K,V) = softmax(QK^T / √d_k) · V
Self-Attention:  Q = XWq, K = XWk, V = XWv
Multi-Head:      MultiHead = Concat(head₁,...,headₕ) · Wo
                 headᵢ = Attention(QWᵢq, KWᵢk, VWᵢv)
FFN:             FFN(x) = W₂ · ReLU(W₁x + b₁) + b₂
LayerNorm:       LN(x) = γ · (x - μ) / √(σ² + ε) + β
Sinusoidal PE:   PE(pos,2i) = sin(pos/10000^(2i/d))
                 PE(pos,2i+1) = cos(pos/10000^(2i/d))
BERT:            P(token | context_left, context_right)
GPT:             P(token | context_left)  — causal
```

---

*Each section follows: Analogy → Concept → Diagram → Misconceptions → Quiz → Interview Answers → Code*
