# Phase 4 — Recurrent Networks & Sequences (RNN / LSTM / GRU)

> **Goal:** Understand how neural networks handle ordered, sequential data.



---

## Topic Structure

```
┌─────────────────────────────────────────────────────────────┐
│  TOPIC 4.x — Topic Name                                     │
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

- [4.1 The Sequential Data Problem](#41-the-sequential-data-problem)
- [4.2 Vanilla RNN & Hidden State](#42-vanilla-rnn--hidden-state)
- [4.3 Vanishing Gradient Problem](#43-vanishing-gradient-problem)
- [4.4 LSTM — Long Short-Term Memory](#44-lstm--long-short-term-memory)
- [4.5 GRU — Gated Recurrent Unit](#45-gru--gated-recurrent-unit)

---

<a name="41-the-sequential-data-problem"></a>
## 4.1 The Sequential Data Problem

### 🧠 Real-World Analogy
"Dog bites man" vs. "Man bites dog" — same words, completely different meaning. Order matters. A standard ANN treats each input independently; sequences need memory.

### 📖 Concept Deep-Dive

Sequential data has an inherent order where position carries meaning. Text, speech, video, time series — all require models that understand temporal relationships.

```
Non-sequential (ANN):            Sequential (RNN needed):
  Input: [age, salary, debt]        Input: ["I", "love", "Paris"]
  Order doesn't matter              Order ENTIRELY changes meaning

Types of sequential problems:
  One-to-Many:   image → caption
  Many-to-One:   sentence → sentiment
  Many-to-Many:  sentence → translation
  
  Input:  ●         ● ● ●       ● ● ●       ● ● ●
          ↓         ↓ ↓ ↓       ↓ ↓ ↓       ↓ ↓ ↓
  Output: ● ● ●         ●       ● ● ●       ● ● ●
```

### 🖼️ Diagram

```
Why order matters for sequences:

  "The cat sat on the mat"
   ↓
  If shuffled: "mat the on sat cat the"
   ↓
  Meaning completely destroyed

  ANN approach (wrong):
    Each word → independent feature vector → fixed output
    Ignores "cat" comes before "sat"

  RNN approach (correct):
    Process word by word, carrying a "memory" (hidden state)
    "I" → h₁ → "love" → h₂ → "Paris" → h₃ → output
```

### ⚠️ Common Misconceptions
- **"You can just pad sequences and use an ANN"** — padding fixes length but doesn't capture temporal dependencies
- **"RNNs read all input at once"** — they process one element at a time, sequentially

### 📝 Quiz (7 MCQs)

1. **What type of architecture handles "sentence → single sentiment label"?**
   **Answer:** Many-to-one RNN. Many input tokens, one output label.

2. **What makes text data inherently sequential?**
   **Answer:** Word meaning depends on surrounding words and their order. "Not good" vs. "good not" have different meanings.

3. **Name a task that is many-to-many.**
   **Answer:** Machine translation (English sentence → French sentence), named entity recognition, video frame labeling.

4. **What is the key limitation of ANNs for sequential data?**
   **Answer:** ANNs have fixed-size inputs and no concept of order or memory. They process all inputs simultaneously and independently.

5. **An image captioning task (image → sentence) is what type?**
   **Answer:** One-to-many: one input (image), sequence of outputs (words).

6. **Why can't we just use a bag-of-words approach?**
   **Answer:** Bag-of-words discards word order, losing meaning. "The dog bit the man" and "The man bit the dog" become identical.

7. **What types of data are inherently sequential?**
   **Answer:** Text, speech/audio, video, time series (stock prices, weather), DNA sequences, music.

### 💬 Interview Questions & Answers

**Q: Why can't we just pad sequences and use a standard ANN?**
**A:** Padding fixes the input length but doesn't capture temporal relationships. An ANN treats each position independently — it doesn't know that word 3 depends on words 1-2. Also, ANNs need fixed-size inputs, so you'd need to pad all sequences to the maximum length, wasting computation on padding tokens. RNNs process variable-length sequences naturally and share parameters across time steps.

**Q: What is the difference between a stateful and stateless RNN?**
**A:** Stateless RNN: hidden state is reset to zero at the beginning of each sequence. Each sequence is processed independently. Stateless RNN: hidden state is preserved across batches — the final state of one batch becomes the initial state of the next. Stateful is useful for very long sequences split across batches but requires careful batch ordering.

**Q: Name three real-world sequence modeling tasks.**
**A:** (1) Machine translation — converting text from one language to another. (2) Speech recognition — converting audio waveforms to text transcripts. (3) Stock price prediction — forecasting future prices based on historical time series. All require modeling temporal dependencies.

### 💻 Code Snippet

```python
import numpy as np

def one_hot_encode(sequence, vocab_size):
    """Convert word indices to one-hot vectors"""
    encoded = np.zeros((len(sequence), vocab_size))
    for i, word_idx in enumerate(sequence):
        encoded[i, word_idx] = 1
    return encoded

# Sequential data example
words = ["I", "love", "Paris"]
vocab = {"I": 0, "love": 1, "Paris": 2, "hate": 3}
indices = [vocab[w] for w in words]
one_hot = one_hot_encode(indices, len(vocab))
print(f"Sequence: {words}")
print(f"Shape: {one_hot.shape}")  # (3, 4)
# Each word is a separate time step — order is preserved
```

---

<a name="42-vanilla-rnn--hidden-state"></a>
## 4.2 Vanilla RNN & Hidden State

### 🧠 Real-World Analogy
Passing a sticky note from person to person in a chain. Each person reads the note, adds their knowledge, and passes the updated note forward.

### 📖 Concept Deep-Dive

```
At each time step t:

  hₜ = tanh(Wₓ·xₜ + Wₕ·hₜ₋₁ + b)

  xₜ = current input
  hₜ₋₁ = previous hidden state (the "memory")
  hₜ = new hidden state

Unrolled RNN:
  x₁ ──► [RNN cell] ──h₁──► [RNN cell] ──h₂──► [RNN cell] ──h₃──► output
               ↑                  ↑                  ↑
           (same weights W — shared across all time steps)
```

**Key Property:** Same weights W are reused at every step — the network learns a *general* transition function, not a per-step function.

### 🖼️ Diagram

```
RNN Cell (single step):

  h_{t-1} ──────┐
                 │
  x_t ─────────►[+]──► tanh ──► h_t
                 │
  (weights shared across all steps)

Unrolled through time:

  x₁    x₂    x₃    x₄
  │     │     │     │
  ▼     ▼     ▼     ▼
 [RNN] [RNN] [RNN] [RNN]   ← same cell, same weights
  │     │     │     │
  h₁    h₂    h₃    h₄
  │     │     │     │
  ▼     ▼     ▼     ▼
  y₁    y₂    y₃    y₄

  Each h_t contains information from ALL previous inputs
```

### ⚠️ Common Misconceptions
- **"Each time step has different weights"** — no, weights are shared across all time steps (this is crucial for generalization)
- **"The hidden state stores exact inputs"** — it stores a compressed representation, not exact inputs

### 📝 Quiz (7 MCQs)

1. **What carries information from one time step to the next in an RNN?**
   **Answer:** The hidden state hₜ — a vector that summarizes all inputs seen so far.

2. **Are the weights different at each time step?**
   **Answer:** No — the same weights (Wₓ, Wₕ, b) are shared across all time steps. This enables the RNN to handle variable-length sequences.

3. **What activation is commonly used in the vanilla RNN cell?**
   **Answer:** Tanh (keeps hidden state values in [-1, 1], preventing unbounded growth).

4. **What is Backpropagation Through Time (BPTT)?**
   **Answer:** Backpropagation applied to the unrolled RNN. Gradients flow backward through each time step to update the shared weights.

5. **The output at time step t depends on:**
   *(A) Only x_t (B) x_t and h_{t-1} (C) All previous inputs x_1 to x_t (D) Only the final input*
   **Answer:** (C) — Through the chain of hidden states, hₜ indirectly depends on all x₁ to xₜ.

6. **What are the learnable parameters in a vanilla RNN?**
   **Answer:** Wₓ (input-to-hidden), Wₕ (hidden-to-hidden), and b (bias). These are shared across all time steps.

7. **What is the computational complexity of an RNN for T time steps?**
   **Answer:** O(T × h²) where h is the hidden state size. Sequential — cannot be parallelized across time.

### 💬 Interview Questions & Answers

**Q: Why is weight sharing across time steps important in RNNs?**
**A:** Weight sharing means the RNN learns a general transition function — the same rule for "how to update the hidden state given new input" applies regardless of position in the sequence. This: (1) dramatically reduces parameters (vs. separate weights per step), (2) enables handling variable-length sequences, (3) provides regularization (the model can't memorize position-specific patterns), and (4) allows the model to generalize patterns learned at one position to other positions.

**Q: What is Backpropagation Through Time (BPTT)?**
**A:** BPTT unrolls the RNN through all time steps, creating a deep feedforward network where each layer is a copy of the RNN cell. Standard backpropagation is then applied. The gradients of the loss at time t flow backward through each time step. The total gradient for shared weights is the sum of gradients from all time steps. Problem: for long sequences, gradients must flow through many tanh derivatives, causing vanishing gradients.

**Q: What is the difference between a hidden state and a cell state?**
**A:** In vanilla RNNs, there's only a hidden state. In LSTMs, there are two: the hidden state (hₜ) is the short-term output — what the RNN exposes at each step. The cell state (cₜ) is the long-term memory — an internal conveyor belt that flows through the LSTM with minimal transformations, allowing gradients to flow unimpeded across many time steps.

### 💻 Code Snippet

```python
import numpy as np

class VanillaRNN:
    def __init__(self, input_size, hidden_size):
        self.Wx = np.random.randn(input_size, hidden_size) * 0.01
        self.Wh = np.random.randn(hidden_size, hidden_size) * 0.01
        self.b = np.zeros(hidden_size)

    def step(self, x, h_prev):
        """Single RNN step"""
        h = np.tanh(x @ self.Wx + h_prev @ self.Wh + self.b)
        return h

    def forward(self, X):
        """Process sequence: X shape (T, input_size)"""
        h = np.zeros(self.Wh.shape[0])  # initial hidden state
        hidden_states = []
        for x in X:
            h = self.step(x, h)
            hidden_states.append(h)
        return np.array(hidden_states)

# Example
rnn = VanillaRNN(input_size=10, hidden_size=32)
sequence = np.random.randn(5, 10)  # 5 time steps, 10 features
states = rnn.forward(sequence)
print(f"Hidden states shape: {states.shape}")  # (5, 32)
```

---

<a name="43-vanishing-gradient-problem"></a>
## 4.3 Vanishing Gradient Problem

### 🧠 Real-World Analogy
The "telephone game." A message whispered across 100 people becomes unrecognizable. Long sequences suffer the same fate — early inputs have nearly zero influence on later outputs.

### 📖 Concept Deep-Dive

```
During backpropagation through 100 time steps:
  Gradient at step 100
      × sigmoid'(z₉₉)     ← typically < 0.25
      × sigmoid'(z₉₈)     ← < 0.25 again
      × ...
      × sigmoid'(z₁)

  After 100 multiplications of numbers < 1:
  Gradient ≈ 0.25^100 ≈ 10⁻⁶⁰  →  effectively zero!

Result: Early time steps get NO learning signal
        Long-term dependencies cannot be learned

Exploding gradient (opposite problem):
  Gradients > 1 compounded → NaN / infinity
  Fix: Gradient clipping (cap gradient norm at a threshold)
```

### 🖼️ Diagram

```
Vanishing Gradient Through Time:

  ∂L/∂h₁₀₀ = 1.0
  ∂L/∂h₉₉  = 1.0 × 0.25 = 0.25
  ∂L/∂h₉₈  = 0.25 × 0.25 = 0.0625
  ...
  ∂L/∂h₁   = 0.25^99 ≈ 0
              ↑
  Early layers get almost zero gradient → can't learn

Exploding Gradient:

  ∂L/∂h₁₀₀ = 1.0
  ∂L/∂h₉₉  = 1.0 × 3.0 = 3.0
  ∂L/∂h₉₈  = 3.0 × 3.0 = 9.0
  ...
  ∂L/∂h₁   = 3.0^99 = NaN (overflow!)

  Fix: gradient clipping — if ||g|| > threshold: g = g × threshold/||g||
```

### ⚠️ Common Misconceptions
- **"Vanishing gradient only affects RNNs"** — it affects any deep network, but is especially severe in RNNs due to sequential multiplication through time
- **"ReLU solves vanishing gradient in RNNs"** — ReLU helps but doesn't fully solve it; the hidden-to-hidden weight matrix eigenvalues matter

### 📝 Quiz (7 MCQs)

1. **What causes the vanishing gradient in RNNs?**
   **Answer:** Repeated multiplication of small gradient values (e.g., tanh derivatives < 1) during BPTT, causing gradients to exponentially shrink.

2. **What is gradient clipping?**
   **Answer:** Capping the gradient norm so it doesn't explode. If ||gradient|| > threshold, scale it down proportionally.

3. **Which architecture was specifically designed to solve vanishing gradients in sequences?**
   **Answer:** LSTM (Long Short-Term Memory) — uses a cell state highway with additive updates.

4. **The opposite of vanishing gradient is:**
   *(A) Saddle points (B) Exploding gradient (C) Overfitting (D) Underfitting*
   **Answer:** (B) — Exploding gradient: gradients grow exponentially, causing NaN/overflow.

5. **What is the maximum derivative of tanh?**
   **Answer:** 1.0 (at x=0). This is better than sigmoid (max 0.25) but gradients still vanish through many multiplications.

6. **What is truncated BPTT?**
   **Answer:** Backprop through only the last K time steps instead of the full sequence. Reduces vanishing gradient at the cost of losing long-range dependency learning.

7. **Why does the vanishing gradient prevent learning long-term dependencies?**
   **Answer:** The gradient signal from the loss at step t can't reach weights that affect inputs at step t-100 — it's effectively zero by then, so those weights don't update.

### 💬 Interview Questions & Answers

**Q: Why does tanh make vanishing gradients worse than ReLU?**
**A:** Tanh derivative maxes at 1.0 and quickly drops toward 0 for large/small inputs. After many time steps, the product of these derivatives (each ≤ 1) shrinks exponentially. ReLU has a constant derivative of 1 for positive inputs, so gradients don't shrink when inputs are positive. However, ReLU can cause exploding gradients (products of 1.0 × 1.0 × ...) and doesn't help with negative inputs (gradient = 0).

**Q: What does "long-term dependency" mean in practice for NLP?**
**A:** A long-term dependency is when a word early in a sentence affects the interpretation of a word much later. Example: "The cat, which was sitting on the mat that my grandmother bought from the store, was sleeping." The verb "was sleeping" depends on "cat" (subject), which is 15+ words earlier. A vanilla RNN can't learn this dependency because the gradient from "was sleeping" can't reach "cat."

**Q: How does truncated BPTT help in practice?**
**A:** Truncated BPTT limits gradient flow to the last K time steps, making training faster and reducing vanishing gradients for those K steps. Tradeoff: the model can only learn dependencies within K steps. In practice, K is chosen based on the expected maximum dependency length (e.g., K=50 for language modeling). It's a practical compromise when full BPTT is too expensive or unstable.

### 💻 Code Snippet

```python
import numpy as np

def clip_gradients(grads, max_norm=5.0):
    """Clip gradient norm to prevent exploding gradients"""
    total_norm = np.sqrt(sum(np.sum(g**2) for g in grads))
    if total_norm > max_norm:
        scale = max_norm / total_norm
        grads = [g * scale for g in grads]
    return grads, total_norm

# Demonstrate vanishing gradient
def sigmoid_derivative(x):
    s = 1 / (1 + np.exp(-x))
    return s * (1 - s)

# Gradient through 100 sigmoid layers
grad = 1.0
for i in range(100):
    grad *= sigmoid_derivative(0.0)  # max derivative = 0.25
print(f"After 100 sigmoid layers: {grad:.2e}")  # ≈ 0

# With ReLU (positive inputs)
grad = 1.0
for i in range(100):
    grad *= 1.0  # ReLU derivative for positive input
print(f"After 100 ReLU layers: {grad:.2f}")  # 1.0
```

---

<a name="44-lstm--long-short-term-memory"></a>
## 4.4 LSTM — Long Short-Term Memory

### 🧠 Real-World Analogy
A smart notebook with three controls: a forget button (erase old info), a write button (add new info), and a read button (decide what to output now).

### 📖 Concept Deep-Dive

```
LSTM has TWO states:
  hₜ = hidden state  (short-term memory, like working memory)
  cₜ = cell state    (long-term memory, the conveyor belt)

Three Gates (all learned, all between 0 and 1):

  Forget Gate fₜ:   "How much of the old cell state to keep?"
    fₜ = σ(Wf·[hₜ₋₁, xₜ] + bf)

  Input Gate iₜ:    "How much new info to write?"
    iₜ = σ(Wi·[hₜ₋₁, xₜ] + bi)
    c̃ₜ = tanh(Wc·[hₜ₋₁, xₜ] + bc)   ← candidate values

  Output Gate oₜ:   "What to read from cell state now?"
    oₜ = σ(Wo·[hₜ₋₁, xₜ] + bo)

Cell State Update:
  cₜ = fₜ ⊙ cₜ₋₁  +  iₜ ⊙ c̃ₜ
       (forget old)   (write new)

Output:
  hₜ = oₜ ⊙ tanh(cₜ)

The cell state cₜ flows with only element-wise ops → gradients flow unobstructed!
```

### 🖼️ Diagram

```
LSTM Cell:

  c_{t-1} ────────────────[×]──────────[+]──────► c_t ──────────► c_t
                            │            │                    │
                            │            │                    │
  h_{t-1} ────┐             │    c̃_t ───┘                    │
               │             │    (candidate)                 ▼
  x_t ────────►├──► f_t ────┘                        o_t ──[×]──► h_t
               │  (forget)                            (output)
               ├──► i_t ──── (input gate)
               └──► o_t ──── (output gate)

  Gates: sigmoid output [0,1] → controls how much flows through
  Cell state: highway with element-wise multiply/add → gradients flow freely
```

### ⚠️ Common Misconceptions
- **"LSTM has no vanishing gradient"** — it mitigates it significantly but doesn't eliminate it completely (forget gates still multiply)
- **"LSTM and GRU are interchangeable"** — LSTM has more parameters and more control; GRU is simpler and often sufficient

### 📝 Quiz (7 MCQs)

1. **What are the three gates in an LSTM?**
   **Answer:** Forget gate (how much old cell state to keep), Input gate (how much new info to write), Output gate (what to output from cell state).

2. **What is the difference between hidden state and cell state in LSTM?**
   **Answer:** Cell state (cₜ) = long-term memory, flows with minimal transformation. Hidden state (hₜ) = short-term memory / output, computed from cell state via output gate.

3. **How does LSTM avoid vanishing gradients?**
   **Answer:** The cell state highway uses element-wise operations (multiply by gate, add candidate). When forget gate ≈ 1, gradients flow unimpeded through the additive path.

4. **The forget gate uses which activation?**
   *(A) tanh (B) ReLU (C) sigmoid (D) softmax*
   **Answer:** (C) — sigmoid, outputting values in [0, 1] to control how much to keep.

5. **What does the candidate c̃ₜ represent?**
   **Answer:** New information to potentially add to the cell state, computed from current input and previous hidden state.

6. **How many weight matrices does a standard LSTM cell have?**
   **Answer:** 4 sets (Wf, Wi, Wc, Wo) — one for each gate and the candidate. Each has input and recurrent components.

7. **LSTMs were introduced to solve what specific problem?**
   **Answer:** The vanishing gradient problem in vanilla RNNs, enabling learning of long-term dependencies.

### 💬 Interview Questions & Answers

**Q: Explain the LSTM cell in plain English without equations.**
**A:** An LSTM has a long-term memory (cell state) that flows through the network like a conveyor belt. Three gates control what happens: (1) the Forget gate decides what old information to erase from the conveyor belt, (2) the Input gate decides what new information to write onto it, (3) the Output gate decides what to read from the conveyor belt and output as the hidden state. The key innovation: information on the conveyor belt can flow unchanged for many steps (if forget gate ≈ 1), solving the vanishing gradient problem.

**Q: When would you use a bidirectional LSTM?**
**A:** When the entire sequence is available at inference time and context from both directions matters. Examples: named entity recognition ("Paris" could be a person or city depending on surrounding words), sentiment analysis, machine translation (encoder side). Bidirectional LSTMs run two LSTMs: one forward, one backward, concatenating their hidden states. Not suitable for real-time generation (can't look ahead).

**Q: What is peephole LSTM and why was it proposed?**
**A:** Peephole connections allow gates to look at the cell state directly: fₜ = σ(Wf·[cₜ₋₁, hₜ₋₁, xₜ] + bf). The original LSTM gates only saw hₜ₋₁ and xₜ, not cₜ. Peephole lets gates make decisions based on the actual cell contents, which helps with tasks requiring precise timing (e.g., learning to count). In practice, the improvement is marginal and most implementations don't use peepholes.

### 💻 Code Snippet

```python
import numpy as np

class LSTMCell:
    def __init__(self, input_size, hidden_size):
        self.h = hidden_size
        # Combined weight matrices (input + hidden)
        for gate in ['f', 'i', 'c', 'o']:
            setattr(self, f'W{gate}',
                    np.random.randn(input_size + hidden_size, hidden_size) * 0.01)
            setattr(self, f'b{gate}', np.zeros(hidden_size))

    def forward(self, x, h_prev, c_prev):
        combined = np.concatenate([x, h_prev])
        
        f = 1 / (1 + np.exp(- (combined @ self.Wf + self.bf)))  # forget
        i = 1 / (1 + np.exp(- (combined @ self.Wi + self.bi)))  # input
        c_tilde = np.tanh(combined @ self.Wc + self.bc)          # candidate
        o = 1 / (1 + np.exp(- (combined @ self.Wo + self.bo)))  # output
        
        c = f * c_prev + i * c_tilde    # cell state update
        h = o * np.tanh(c)               # hidden state
        
        return h, c

lstm = LSTMCell(input_size=10, hidden_size=32)
x = np.random.randn(10)
h, c = lstm.forward(x, np.zeros(32), np.zeros(32))
print(f"h shape: {h.shape}, c shape: {c.shape}")  # (32,), (32,)
```

---

<a name="45-gru--gated-recurrent-unit"></a>
## 4.5 GRU — Gated Recurrent Unit

### 🧠 Real-World Analogy
LSTM's lighter sibling. Same idea — gated memory — but with fewer controls and merged into one state. Faster to train, comparable performance.

### 📖 Concept Deep-Dive

```
GRU has only ONE state: hₜ (no separate cell state)
GRU has only TWO gates:

  Reset Gate rₜ:   "How much past to consider when writing?"
    rₜ = σ(Wr·[hₜ₋₁, xₜ])

  Update Gate zₜ:  "How much of old state to keep vs. new candidate?"
    zₜ = σ(Wz·[hₜ₋₁, xₜ])

  New candidate:
    h̃ₜ = tanh(W·[rₜ ⊙ hₜ₋₁, xₜ])

  Final update:
    hₜ = (1 - zₜ) ⊙ hₜ₋₁  +  zₜ ⊙ h̃ₜ
```

### 🖼️ Diagram

```
LSTM vs GRU:
┌──────────────┬──────────┬──────────┐
│              │  LSTM    │  GRU     │
├──────────────┼──────────┼──────────┤
│ States       │  2 (h,c) │  1 (h)   │
│ Gates        │  3       │  2       │
│ Parameters   │  More    │  Fewer   │
│ Performance  │  ~Equal  │  ~Equal  │
│ Train Speed  │  Slower  │  Faster  │
└──────────────┴──────────┴──────────┘

GRU Cell:

  h_{t-1} ──────────────────────┬────(1-z_t)──┐
           │                     │              │
           ├──► r_t (reset)      │              ▼
           ├──► z_t (update)     │           [+]─────► h_t
           │         │           │              ▲
           │         │  h̃_t ────z_t────────────┘
           │         │  (candidate)    (new info)
           │         │
  x_t ────►┘─────────┘
```

### ⚠️ Common Misconceptions
- **"GRU is always better than LSTM"** — GRU is simpler and faster, but LSTM may perform better on tasks requiring precise long-term memory
- **"GRU has a cell state"** — no, GRU only has one state (hₜ); the cell state concept is LSTM-specific

### 📝 Quiz (7 MCQs)

1. **How many gates does a GRU have compared to LSTM?**
   **Answer:** GRU has 2 gates (reset, update). LSTM has 3 (forget, input, output).

2. **What does the update gate in GRU control?**
   **Answer:** How much of the old hidden state to keep vs. how much of the new candidate to use. It blends old and new information.

3. **Why might you choose GRU over LSTM?**
   **Answer:** Fewer parameters → faster training, less data needed, easier to tune. Performance is often comparable, especially for shorter sequences.

4. **The reset gate in GRU controls:**
   *(A) How much old state to output (B) How much past information to consider when computing new candidate (C) The learning rate (D) The number of layers*
   **Answer:** (B) — The reset gate determines how much of the previous hidden state to use in computing the candidate.

5. **GRU merges which two LSTM gates into one?**
   **Answer:** Forget gate and input gate → merged into the update gate. When zₜ ≈ 1, forget (keep old); when zₜ ≈ 0, input (use new).

6. **Which has more parameters: LSTM or GRU?**
   **Answer:** LSTM — it has 4 weight matrices (3 gates + candidate) vs. GRU's 3 (reset, update, candidate).

7. **Why have both LSTM and GRU been largely replaced by Transformers?**
   **Answer:** Transformers parallelize across the sequence (RNNs are sequential), handle long-range dependencies better via attention, and scale more effectively with modern hardware.

### 💬 Interview Questions & Answers

**Q: In what scenarios does LSTM outperform GRU?**
**A:** LSTM tends to outperform GRU when: (1) the dataset is large enough to train the extra parameters, (2) long-term dependencies are critical (LSTM's separate cell state provides a cleaner gradient highway), (3) precise memory control is needed (3 gates offer finer control than 2). For simpler tasks or smaller datasets, GRU's fewer parameters give it a regularization advantage.

**Q: Explain how GRU merges the forget and input gate of LSTM.**
**A:** In LSTM, the forget gate fₜ controls "how much old cell state to keep" and the input gate iₜ controls "how much new candidate to add." In GRU, the update gate zₜ handles both: hₜ = (1 - zₜ) ⊙ h̃ₜ + zₜ ⊙ hₜ₋₁. When zₜ → 1, hₜ → hₜ₋₁ (keep old = forget gate dominant). When zₜ → 0, hₜ → h̃ₜ (use new = input gate dominant). One gate does the job of two.

**Q: Why have both LSTM and GRU been largely replaced by Transformers?**
**A:** Three fundamental limitations of recurrent architectures: (1) Sequential processing — each step depends on the previous, preventing parallelization. Transformers process all positions simultaneously. (2) Long-range dependencies — even with gates, gradients degrade over hundreds of steps. Attention directly connects any two positions. (3) Scalability — RNNs can't leverage modern parallel hardware (GPUs/TPUs) as effectively as Transformers' matrix operations.

### 💻 Code Snippet

```python
import numpy as np

class GRUCell:
    def __init__(self, input_size, hidden_size):
        self.h = hidden_size
        for gate in ['r', 'z']:
            setattr(self, f'W{gate}',
                    np.random.randn(input_size + hidden_size, hidden_size) * 0.01)
            setattr(self, f'b{gate}', np.zeros(hidden_size))
        self.W = np.random.randn(input_size + hidden_size, hidden_size) * 0.01
        self.b = np.zeros(hidden_size)

    def forward(self, x, h_prev):
        combined = np.concatenate([x, h_prev])
        
        r = 1 / (1 + np.exp(- (combined @ self.Wr + self.br)))  # reset
        z = 1 / (1 + np.exp(- (combined @ self.Wz + self.bz)))  # update
        
        combined_r = np.concatenate([x, r * h_prev])
        h_tilde = np.tanh(combined_r @ self.W + self.b)         # candidate
        
        h = (1 - z) * h_prev + z * h_tilde                      # final
        return h

gru = GRUCell(input_size=10, hidden_size=32)
h = gru.forward(np.random.randn(10), np.zeros(32))
print(f"h shape: {h.shape}")  # (32,)
```

---

## Quick Reference: Phase 4 Key Formulas

```
Vanilla RNN:    hₜ = tanh(Wₓ·xₜ + Wₕ·hₜ₋₁ + b)
LSTM Gates:     fₜ = σ(Wf·[hₜ₋₁, xₜ] + bf)    (forget)
                iₜ = σ(Wi·[hₜ₋₁, xₜ] + bi)    (input)
                oₜ = σ(Wo·[hₜ₋₁, xₜ] + bo)    (output)
LSTM Cell:      cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ tanh(Wc·[hₜ₋₁, xₜ] + bc)
LSTM Output:    hₜ = oₜ ⊙ tanh(cₜ)
GRU:            rₜ = σ(Wr·[hₜ₋₁, xₜ])
                zₜ = σ(Wz·[hₜ₋₁, xₜ])
                h̃ₜ = tanh(W·[rₜ ⊙ hₜ₋₁, xₜ])
                hₜ = (1-zₜ) ⊙ hₜ₋₁ + zₜ ⊙ h̃ₜ
Gradient clip:  if ||g|| > max_norm: g *= max_norm / ||g||
```

---

*Each section follows: Analogy → Concept → Diagram → Misconceptions → Quiz → Interview Answers → Code*
