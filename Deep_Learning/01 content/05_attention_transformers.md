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

The attention mechanism was born out of a fundamental limitation in sequence-to-sequence models. In a classic encoder-decoder RNN, the encoder processes the entire input sequence and compresses everything it has learned into a single fixed-size context vector. This vector is then passed to the decoder, which uses it to generate the output one token at a time. The problem is obvious: no single vector of fixed dimensionality can faithfully encode all the nuances of a long, complex input sequence. Information about early tokens gets diluted as the encoder processes later ones, and the decoder is forced to reconstruct the output from this bottleneck. For short sentences this works tolerably well, but as sequence length grows — paragraphs, documents, audio signals — the quality degrades sharply because critical details are lost in compression.

Attention solves this by giving the decoder direct access to all of the encoder's hidden states at every decoding step. Instead of relying on one compressed summary, the decoder computes a set of attention weights over the full sequence of encoder outputs. Each weight represents how relevant a particular input position is to the current output token being generated. The weights are normalized (via softmax) so they sum to 1.0, forming a probability distribution. The context vector is then constructed as a weighted sum of all encoder hidden states — positions with higher attention weights contribute more to the context. This means the decoder can dynamically shift its focus: when generating the French word "chat," it can attend strongly to the English word "cat" while largely ignoring the rest of the sentence.

The practical implications of this are profound. Attention removes the information bottleneck entirely — the decoder has direct, per-step access to any input position. This dramatically improves translation quality on long sentences, enables better handling of long-range dependencies, and makes the model more robust to reordering between source and target languages. Beyond the original encoder-decoder translation setting, attention has become a foundational building block. Self-attention — where tokens in a single sequence attend to each other — is the core of the Transformer architecture. The computational mechanism itself is elegantly simple: dot products between vectors followed by a softmax normalization. This means attention can be implemented as highly efficient matrix multiplications, enabling massive parallelization on modern GPUs — a practical advantage that ultimately made training billion-parameter language models feasible.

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

In traditional attention (like Bahdanau), the decoder state is compared against each encoder hidden state using a learned alignment function. Self-attention generalizes this idea: instead of two separate sequences, a single sequence attends to itself. Every token in the sequence computes how relevant every other token — including itself — is to its own representation. This is the mechanism at the heart of the Transformer, and understanding the Query / Key / Value framework is essential to understanding why Transformers work as well as they do.

The key idea is that each token generates three separate vectors through learned linear projections of its embedding. The Query vector represents what information this token is looking for — think of it as a search query. The Key vector represents what information this token offers — like a label or index in a database. The Value vector contains the actual content or meaning that gets passed along. The attention score between any two tokens is computed as the dot product of one token's Query with the other token's Key, scaled by the square root of the key dimension (d_k). This scaling factor is critical: without it, large dot products push the softmax function into saturation, producing near-one-hot distributions with vanishingly small gradients that stall training. The scores are then normalized via softmax to produce attention weights, and each token's output is a weighted sum of all Value vectors.

Self-attention differs from cross-attention in an important structural way. In self-attention, the Queries, Keys, and Values all come from the same sequence — each token attends to every other token within that sequence. In cross-attention, the Queries come from one sequence (e.g., the decoder) while the Keys and Values come from another (e.g., the encoder). Cross-attention is the bridge between modalities or between an encoder and decoder. The practical consequence of self-attention's O(n²) complexity — every token attending to every other token — is that doubling the sequence length quadruples the computation. This is the primary bottleneck for processing very long sequences and has motivated an entire subfield of research into efficient attention variants (sparse attention, linear attention, FlashAttention). A subtler consequence is that self-attention is permutation invariant: without positional encoding, shuffling the input tokens produces identical attention patterns (just shuffled). The mechanism has no inherent sense of order, which is why positional encoding is essential. The Q/K/V decomposition gives the model tremendous flexibility — each token can learn what to search for, what to advertise, and what to actually share, enabling rich and nuanced inter-token communication.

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

Single-head attention computes one set of attention weights per layer — one pattern of "who attends to whom." This is powerful, but it forces the model to average all types of relationships into a single pattern. Consider the sentence "The cat that was on the mat sat down." A single attention head might compromise between syntactic dependencies (sat → cat), positional locality (sat → was), and semantic similarity. Multi-head attention addresses this by running multiple attention computations in parallel, each with its own learned projection matrices. The intuition is that different heads can specialize in capturing different types of relationships simultaneously, rather than forcing one head to do everything.

Each of the h heads has its own Query, Key, and Value projection matrices: head_i computes Attention(X·W_i^q, X·W_i^k, X·W_i^v). The outputs of all heads are concatenated along the feature dimension and then projected through a learned output matrix W_o back to the model dimension d_model. A crucial implementation detail is that this does not multiply the computational cost by h. Instead of h separate small projections, modern implementations perform one large Q, K, V projection (d_model → d_model) and then reshape the result into h heads of dimension d_k = d_model / h. The total computation is approximately the same as single-head attention with the same d_model — the benefit is purely representational, not computational. Each head operates in a lower-dimensional subspace, but collectively they capture a richer set of relationships than a single full-dimensional head could.

Research into attention head behavior reveals genuine specialization. Some heads learn to attend to adjacent tokens (positional heads), others focus on syntactic dependencies like subject-verb or determiner-noun agreement, and others track rare or semantically significant tokens. The output projection W_o is essential: it allows the representations from different heads to interact and mix after concatenation. Without it, each head's output would remain isolated. W_o creates a learnable linear combination across all heads, enabling one head's syntactic detection to influence another's semantic processing. This is also why stacking many multi-head attention layers works so well in practice — the representational diversity and redundancy across heads provides stable gradients and rich feature learning, which is why models like BERT-base use 12 Transformer layers with 12 heads each, and GPT-3 uses 96 layers with 96 heads.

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

The need for positional encoding arises directly from a structural property of self-attention: it operates on sets, not sequences. When computing attention, each token's Query is dot-producted against every other token's Key — but this computation depends only on the content of the tokens, not their positions. If you shuffle the input tokens, the attention scores remain identical (just reordered). For natural language, this is a fatal flaw: "dog bites man" and "man bites dog" would produce the same internal representations. Since self-attention cannot inherently distinguish order, we must explicitly inject positional information into the model.

The original Transformer paper proposed sinusoidal positional encoding: each position is assigned a unique vector where dimensions alternate between sine and cosine functions at different frequencies. The even dimensions use sine and the odd dimensions use cosine, with the frequency decreasing geometrically across dimensions (controlled by the base frequency 10000). Higher dimensions oscillate rapidly, encoding fine-grained position differences (distinguishing position 5 from position 6), while lower dimensions oscillate slowly, encoding broader sequential structure (distinguishing the beginning from the end of a sequence). Each position receives a unique "fingerprint" — a distinct pattern of sine and cosine values. The choice of sinusoidal functions is not arbitrary: the dot product between two position encodings depends only on the relative distance between them, not on their absolute positions. This means the model can learn to extract relative position information from these encodings. An additional practical advantage is that sinusoidal encodings are deterministic and continuous — they can generalize to sequence lengths longer than those seen during training, unlike learned embeddings which have no defined values beyond their training length.

The encoding is added directly to the token embedding before being fed into the first Transformer layer, so the model receives a composite signal that blends semantic meaning with positional information. Modern architectures have introduced several alternatives to the original sinusoidal approach. Learned positional embeddings (used in BERT) treat each position as a trainable lookup table — simple and effective, but limited to a maximum sequence length. Rotary Position Embeddings (RoPE), used in LLaMA and most modern open-source LLMs, encode position by rotating Q and K vectors in 2D subspaces; since the rotation depends on position, the attention dot product naturally encodes relative distance, and the method extrapolates gracefully to longer sequences. ALiBi takes a different approach entirely, adding a simple linear bias proportional to the distance between tokens directly to the attention scores — no extra parameters, no added computation, and strong length extrapolation. Each method represents a different trade-off between simplicity, expressiveness, and the ability to handle sequences longer than those seen during training.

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

The Transformer architecture, introduced in the landmark 2017 paper "Attention Is All You Need," replaced recurrence and convolution entirely with self-attention. The motivation was clear: RNNs process sequences step by step, making them slow to train and prone to forgetting long-range dependencies. Convolutions have limited receptive fields and require many layers to capture distant relationships. Self-attention, by contrast, computes pairwise interactions between all positions in a single operation — it is fully parallelizable and has a direct path between any two positions regardless of distance. The Transformer took these properties and built a complete sequence-to-sequence architecture around them.

The architecture consists of an encoder and a decoder, each composed of N identical layers stacked on top of each other. The encoder processes the input through repeated application of two sub-layers: multi-head self-attention (where every token attends to every other token in the input) and a position-wise feed-forward network (a two-layer MLP applied independently to each token position). Around each sub-layer, a residual connection feeds the input directly to the output, followed by layer normalization — this is critical for training deep networks, as it prevents vanishing gradients and stabilizes the distribution of activations across layers. The decoder mirrors this structure but adds a third sub-layer: cross-attention, where the decoder's Queries attend to the encoder's Keys and Values, allowing the output generation to be guided by the input representation. The decoder's self-attention is additionally masked (using a causal mask) so that each position can only attend to earlier positions — this enforces the autoregressive property needed for left-to-right generation. The final output passes through a linear layer and softmax to produce a probability distribution over the vocabulary.

This encoder-decoder design is versatile, but three architectural variants have emerged from it. Encoder-only models (like BERT) use just the encoder stack and excel at understanding tasks — classification, named entity recognition, and extractive question answering — where the model needs bidirectional context. Decoder-only models (like GPT) use just the decoder stack with causal masking and dominate generation tasks — text completion, dialogue, and creative writing — where tokens must be produced one at a time. Encoder-decoder models (like T5 and BART) use both stacks and are ideal for sequence-to-sequence tasks like translation and summarization, where there is a clear input-output structure. The feed-forward network in each layer typically expands the hidden dimension to 4x the model size (e.g., 512 → 2048) with a ReLU activation, then projects back down — this gives the model significant per-position non-linear capacity. The O(n²) complexity of self-attention remains the primary bottleneck: doubling the sequence length quadruples the computation. This has driven innovations like FlashAttention (memory-efficient exact attention), sparse attention patterns (Longformer), linear attention approximations (Performer), and sliding window approaches (Mistral) that trade off between computational cost and the ability to model long-range dependencies.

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

BERT and GPT represent two fundamentally different philosophies for extracting knowledge from text, and understanding their distinction is essential for choosing the right tool for any NLP task. Before these models, NLP relied heavily on task-specific architectures — a different model for sentiment analysis, another for named entity recognition, another for question answering. The breakthrough of BERT and GPT was demonstrating that a single pre-trained Transformer, trained on massive amounts of unlabeled text, could be adapted to virtually any downstream task through fine-tuning or prompting. The key difference between them lies in their architecture (encoder vs. decoder) and their pre-training objective, which in turn determines what kinds of tasks they naturally excel at.

BERT uses an encoder-only architecture and is trained with the Masked Language Model (MLM) objective: randomly mask approximately 15% of input tokens and train the model to predict the original tokens from the surrounding bidirectional context. When BERT sees "The [MASK] sat on the mat," it uses both the left context ("The") and the right context ("on the mat") to infer that the masked word is "cat." This bidirectional access is BERT's defining strength — it builds a rich, contextualized representation of every token by considering the full surrounding context. This makes BERT exceptionally powerful for understanding tasks: text classification, named entity recognition, extractive question answering, semantic similarity, and feature extraction. BERT also introduced the [CLS] token — a special token prepended to every input whose final hidden state serves as an aggregate representation of the entire sequence, directly usable for classification. GPT, by contrast, uses a decoder-only architecture trained with a causal language modeling objective: predict the next token given all preceding tokens. Because of causal masking, each token can only attend to tokens to its left — it cannot "see the future." This autoregressive design makes GPT a natural text generator: given a prompt, it produces coherent continuations one token at a time. The progression from GPT-1 (117M parameters) through GPT-2 (1.5B), GPT-3 (175B), and beyond revealed a remarkable phenomenon: emergent capabilities. At around 100 billion parameters, models begin exhibiting abilities that were never explicitly trained — in-context learning (performing new tasks from a few examples in the prompt), chain-of-thought reasoning (working through problems step by step), and sophisticated instruction following.

T5 (Text-to-Text Transfer Transformer) takes a different approach by unifying all NLP tasks under a single text-to-text framework. Every task — translation, summarization, classification, question answering — is framed as mapping an input text to an output text, with task-specific prefixes like "translate English to French:" or "summarize:" prepended to the input. T5 uses a full encoder-decoder architecture, giving it both bidirectional understanding (from the encoder) and autoregressive generation (from the decoder). The pre-training plus fine-tuning paradigm that these models established has been transformative: pre-train on vast unlabeled corpora to learn general language patterns, facts, and reasoning abilities, then fine-tune on a small labeled dataset for a specific task. This dramatically reduces the labeled data requirements for each new task and has made large language models practical across countless real-world applications.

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
