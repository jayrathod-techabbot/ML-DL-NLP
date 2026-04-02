# Phase 6 — Generative Models

> **Goal:** Understand models that *create* data rather than just classify it.



---

## Topic Structure

```
┌─────────────────────────────────────────────────────────────┐
│  TOPIC 6.x — Topic Name                                     │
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

- [6.1 Autoencoders](#61-autoencoders)
- [6.2 Variational Autoencoders (VAE)](#62-variational-autoencoders-vae)
- [6.3 GANs — Generative Adversarial Networks](#63-gans--generative-adversarial-networks)
- [6.4 Diffusion Models](#64-diffusion-models)

---

<a name="61-autoencoders"></a>
## 6.1 Autoencoders

### 🧠 Real-World Analogy
Compress a photo into a small description ("sunny beach, 3 people, sunset"), then reconstruct the photo from that description. The compact middle representation is called the latent space.

### 📖 Concept Deep-Dive

```
Autoencoder Architecture:

  Input x          Bottleneck (Latent z)      Reconstructed x̂
  [784 dims]  →   [32 dims]              →   [784 dims]
     │               │                          │
  Encoder        z = bottleneck             Decoder
  (compress)     (forced compression)       (reconstruct)

  Loss = Reconstruction Loss = ||x - x̂||²

  Latent space: low-dimensional representation of the data
  Applications: denoising, anomaly detection, compression

Denoising Autoencoder:
  Input noisy image → Encoder → Latent → Decoder → Clean image
```

### 🖼️ Diagram

```
Standard Autoencoder:

  ┌────────┐     ┌──────┐     ┌────────┐
  │784→256 │ →   │256→32│ →   │32→256  │ → 256→784
  │Encoder │     │Bottle│     │Decoder │
  │  ↓     │     │ neck │     │  ↑     │
  │ Compress│    │  z   │     │Reconstruct│
  └────────┘     └──────┘     └────────┘
  Compresses    Latent z     Reconstructs
  input         (32 dims)    from z

Anomaly Detection:
  Train on normal data → reconstruct → low error = normal
  Anomaly → high reconstruction error → detected!

  Normal:  input → AE → output  error = 0.02  ✓
  Anomaly: input → AE → output  error = 0.85  ✗ ALERT!
```

### ⚠️ Common Misconceptions
- **"Autoencoders generate new data"** — standard autoencoders reconstruct; they can't generate new samples from random latent codes (that's what VAEs do)
- **"Smaller bottleneck is always better"** — too small loses critical information; too large doesn't learn useful compression

### 📝 Quiz (7 MCQs)

1. **What is the bottleneck in an autoencoder?**
   **Answer:** The compressed latent representation with fewer dimensions than the input — forces the network to learn the most important features.

2. **What is the training objective of an autoencoder?**
   **Answer:** Minimize reconstruction loss between input and output (e.g., MSE ||x - x̂||²).

3. **How can autoencoders detect anomalies?**
   **Answer:** High reconstruction error indicates the sample doesn't fit the learned distribution — it's an anomaly.

4. **What is a denoising autoencoder?**
   **Answer:** An autoencoder trained to reconstruct clean data from noisy input, learning robust features.

5. **What happens if the latent space is too large?**
   **Answer:** The autoencoder can simply memorize inputs (copy them) without learning useful representations — no compression.

6. **Autoencoders are trained with what type of learning?**
   *(A) Supervised (B) Unsupervised (C) Reinforcement (D) Semi-supervised*
   **Answer:** (B) — No labels needed; the target is the input itself.

7. **What is a sparse autoencoder?**
   **Answer:** An autoencoder with a sparsity constraint on the latent activations, forcing only a few neurons to be active — learning more efficient representations.

### 💬 Interview Questions & Answers

**Q: What is the difference between a classical autoencoder and a VAE?**
**A:** A classical autoencoder maps each input to a single point in latent space. A VAE maps it to a distribution (mean μ and variance σ). This means: (1) VAE latent space is smooth — small changes in z produce small changes in output, (2) VAE can generate new samples by sampling from the learned distribution, (3) VAE uses KL divergence to regularize the latent space. Classical autoencoders have gaps in latent space — random points produce garbage.

**Q: What are the limitations of autoencoders for generation?**
**A:** Standard autoencoders learn a non-smooth latent space — there are gaps between encoded points. Sampling random z from these gaps produces meaningless outputs. They're excellent for compression, denoising, and anomaly detection, but not for generation. VAEs and GANs solve this by imposing structure on the latent space.

**Q: What is a sparse autoencoder and where is it used in mechanistic interpretability?**
**A:** A sparse autoencoder adds an L1 penalty on the latent activations, forcing most to be zero. This encourages the model to learn disentangled, interpretable features. In mechanistic interpretability (Anthropic, 2023-2024), sparse autoencoders are trained on LLM internal activations to decompose them into interpretable features — each feature corresponds to a specific concept the model has learned.

### 💻 Code Snippet

```python
import numpy as np

class Autoencoder:
    def __init__(self, input_dim, latent_dim):
        self.W1 = np.random.randn(input_dim, latent_dim) * 0.01
        self.W2 = np.random.randn(latent_dim, input_dim) * 0.01

    def encode(self, x):
        return x @ self.W1

    def decode(self, z):
        return z @ self.W2

    def forward(self, x):
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z

    def loss(self, x, x_hat):
        return np.mean((x - x_hat) ** 2)

ae = Autoencoder(784, 32)
x = np.random.randn(1, 784)
x_hat, z = ae.forward(x)
print(f"Input: {x.shape} → Latent: {z.shape} → Output: {x_hat.shape}")
# (1,784) → (1,32) → (1,784)
```

---

<a name="62-variational-autoencoders-vae"></a>
## 6.2 Variational Autoencoders (VAE)

### 🧠 Real-World Analogy
A regular autoencoder maps a photo to a specific zip code. A VAE maps it to a *neighborhood* — a distribution. Sampling anywhere in that neighborhood gives you a new, similar photo.

### 📖 Concept Deep-Dive

```
Standard Autoencoder:
  x → Encoder → z (one fixed point)
  z + noise → different, ugly reconstruction

VAE:
  x → Encoder → μ, σ  (mean and std of a distribution)
  z ~ N(μ, σ²)         (sample from that distribution)
  z → Decoder → x̂

  Loss = Reconstruction Loss + KL Divergence
         (how well we           (how close is q(z|x)
          reconstruct x)         to the prior N(0,1))

  Latent space is smooth and continuous:
  Interpolate between two latent codes → smooth transition in output space
  
  z₁ (cat) ──────────────────► z₂ (dog)
     ↓           ↓                 ↓
    cat         catdog            dog    ← smooth interpolation!
```

### 🖼️ Diagram

```
VAE Architecture:

  x → [Encoder] → μ ──────┐
                    σ ─────┤
                           ▼
                    z = μ + σ · ε     ← reparameterization trick
                    (ε ~ N(0,1))         (ε is random noise)

  z → [Decoder] → x̂

  Loss = Reconstruction + KL Divergence
  L = E[log p(x|z)] - KL(q(z|x) || p(z))
      ↑                    ↑
      How well we          How close is our
      reconstruct          latent distribution
      the input            to standard normal?

Reparameterization Trick:
  z = μ + σ · ε  (sample from distribution)
  ε is NOT learned — it's random noise
  μ and σ ARE learned — they get gradients
  Trick: gradients flow through μ and σ, not through the sampling
```

### ⚠️ Common Misconceptions
- **"VAE outputs are high quality"** — VAE outputs tend to be blurry because the reconstruction loss averages over possible outputs
- **"VAE and GAN do the same thing"** — VAE optimizes a likelihood-based loss; GAN uses adversarial training. Different trade-offs.

### 📝 Quiz (7 MCQs)

1. **What does the VAE encoder output instead of a single point?**
   **Answer:** A distribution — mean μ and variance σ (or log-variance).

2. **What is the KL divergence term in the VAE loss?**
   **Answer:** Regularizes the latent distribution to be close to standard normal N(0,1), ensuring a smooth, well-structured latent space.

3. **Why is VAE's latent space smooth but a standard autoencoder's is not?**
   **Answer:** The KL divergence forces distributions to overlap near N(0,1), and the sampling introduces noise, making the decoder robust to small latent perturbations.

4. **What is the reparameterization trick?**
   **Answer:** Instead of sampling z ~ N(μ, σ²) directly (non-differentiable), compute z = μ + σ · ε where ε ~ N(0,1). Gradients flow through μ and σ.

5. **VAE outputs tend to be blurry because:**
   *(A) The decoder is too small (B) The reconstruction loss averages over possible outputs (C) KL divergence is too large (D) The encoder is wrong*
   **Answer:** (B) — MSE loss averages over all plausible outputs, producing blurry images.

6. **To generate a new sample from a VAE:**
   **Answer:** Sample z ~ N(0,1) (the prior), then pass through the decoder.

7. **The VAE loss has two terms. What are they?**
   **Answer:** Reconstruction loss (how well we reproduce the input) + KL divergence (how close the latent distribution is to the prior N(0,1)).

### 💬 Interview Questions & Answers

**Q: What is the reparameterization trick and why is it needed?**
**A:** We need to sample z from N(μ, σ²) during the forward pass, but sampling is non-differentiable — we can't backpropagate through it. The reparameterization trick: z = μ + σ · ε, where ε ~ N(0,1). Now μ and σ are deterministic (differentiable), and the randomness is in ε (which doesn't need gradients). This allows standard backpropagation through the sampling step.

**Q: How does a VAE differ from a GAN in how it generates samples?**
**A:** VAE: explicitly models the data distribution using an encoder-decoder framework with a likelihood-based loss. Generates by sampling z ~ N(0,1) and decoding. GAN: doesn't model the distribution explicitly. A generator learns to map noise to realistic samples via adversarial training against a discriminator. VAE: stable training, blurry outputs. GAN: unstable training, sharp outputs.

**Q: What are the known weaknesses of VAEs (blurriness)?**
**A:** VAE outputs are blurry because: (1) the reconstruction loss (MSE) penalizes all deviations equally, averaging over plausible outputs, (2) the KL regularization pushes latent distributions toward a simple prior, limiting expressiveness, (3) the decoder must generate from a smooth latent space, which averages out fine details. Solutions: perceptual loss, adversarial training (VAE-GAN), hierarchical VAEs.

### 💻 Code Snippet

```python
import numpy as np

def vae_loss(x, x_hat, mu, log_var):
    """VAE loss = reconstruction + KL divergence"""
    # Reconstruction loss (MSE)
    recon = np.mean((x - x_hat) ** 2)

    # KL divergence: KL(N(mu, sigma) || N(0, 1))
    kl = -0.5 * np.sum(1 + log_var - mu**2 - np.exp(log_var))

    return recon + kl

def reparameterize(mu, log_var):
    """Sample z using reparameterization trick"""
    std = np.exp(0.5 * log_var)
    eps = np.random.randn(*mu.shape)
    return mu + std * eps

# Example
mu = np.array([0.5, -0.3, 0.1])
log_var = np.array([-1.0, -0.5, -2.0])
z = reparameterize(mu, log_var)
print(f"Sampled z: {z.round(3)}")
```

---

<a name="63-gans--generative-adversarial-networks"></a>
## 6.3 GANs — Generative Adversarial Networks

### 🧠 Real-World Analogy
A forger (Generator) creates fake paintings. An art detective (Discriminator) tries to tell real from fake. They compete forever — both getting better. Eventually, the forger is so good the detective can't tell the difference.

### 📖 Concept Deep-Dive

```
GAN Training Loop:

  Real images ──────────────────────────┐
                                         ▼
  Random noise → [Generator G] → Fake images → [Discriminator D] → Real or Fake?
                                                        ↑
                                               Trained to distinguish

  Generator G: minimize  log(1 - D(G(z)))   "fool the discriminator"
  Discriminator D: maximize log(D(x)) + log(1 - D(G(z)))  "catch fakes"

  Training: alternate updating D and G
  
  Convergence: D outputs 0.5 for everything = can't tell real from fake

GAN Variants:
  DCGAN       — CNN-based GAN (stable training)
  CycleGAN    — image-to-image translation without paired data
  StyleGAN    — high-resolution faces with style control
  Pix2Pix     — paired image translation (sketch → photo)
```

### 🖼️ Diagram

```
GAN Architecture:

  z (noise) → [Generator G] → fake image ──┐
                                              ├──→ [Discriminator D] → real/fake
  real image ─────────────────────────────────┘

Mode Collapse:
  Generator only produces limited variety:
  ████ ████ ████  (same output over and over)
  Ignores parts of the data distribution

Training Instability:
  Loss oscillates wildly → one side overpowers the other
  ↗↘↗↘↗↘↗↘↗↘
```

### ⚠️ Common Misconceptions
- **"GANs learn the true data distribution"** — in theory yes, in practice mode collapse means they often learn a subset
- **"GANs are always better than VAEs"** — GANs produce sharper images but are harder to train and less stable

### 📝 Quiz (7 MCQs)

1. **What is mode collapse in GAN training?**
   **Answer:** The generator produces limited variety — only a few types of outputs — ignoring parts of the data distribution.

2. **What does the Discriminator output?**
   **Answer:** Probability that the input is real (between 0 and 1).

3. **At convergence, what does D(G(z)) equal?**
   **Answer:** 0.5 — the discriminator can't distinguish real from fake.

4. **What is the Wasserstein GAN (WGAN)?**
   **Answer:** Uses Wasserstein distance instead of JS divergence. More stable training, meaningful loss metric, less mode collapse.

5. **How do you evaluate GAN quality?**
   **Answer:** FID (Fréchet Inception Distance) — measures distance between real and generated image distributions in feature space. Lower = better.

6. **CycleGAN enables:**
   *(A) Text generation (B) Unpaired image-to-image translation (C) Classification (D) Object detection*
   **Answer:** (B) — Converts photos↔paintings, horses↔zebras without paired training data.

7. **Why have diffusion models largely replaced GANs?**
   **Answer:** Diffusion models have stable training, better mode coverage (no mode collapse), and higher quality outputs. Tradeoff: slower inference.

### 💬 Interview Questions & Answers

**Q: What is the Wasserstein GAN and what problem does it solve?**
**A:** WGAN replaces the JS divergence loss with Wasserstein distance (Earth Mover's Distance). Problems solved: (1) vanishing gradients when D is too good — WGAN provides meaningful gradients even when distributions don't overlap, (2) training instability — WGAN has a smoother loss landscape, (3) mode collapse — WGAN is less prone. WGAN uses weight clipping or gradient penalty instead of the original GAN loss.

**Q: How do you evaluate the quality of a GAN? (FID score)**
**A:** FID (Fréchet Inception Distance): (1) Pass real and generated images through Inception network, (2) extract features, (3) compute mean and covariance for each set, (4) compute Fréchet distance between the two Gaussian distributions. Lower FID = generated images more similar to real ones. FID captures both quality (sharpness) and diversity (mode coverage). Typical values: real data FID ≈ 0, good GAN ≈ 10-50.

**Q: Why have diffusion models largely replaced GANs for image synthesis?**
**A:** GANs suffer from: (1) training instability (generator vs discriminator balance is fragile), (2) mode collapse, (3) no meaningful loss metric during training. Diffusion models: (1) have a simple, stable denoising loss (no adversarial game), (2) cover the full data distribution, (3) produce state-of-the-art quality (DALL-E, Stable Diffusion, Midjourney). Tradeoff: diffusion requires many denoising steps (slow inference).

### 💻 Code Snippet

```python
import numpy as np

def gan_discriminator_loss(real_preds, fake_preds):
    """Discriminator wants: D(real) → 1, D(fake) → 0"""
    d_real = -np.mean(np.log(real_preds + 1e-8))
    d_fake = -np.mean(np.log(1 - fake_preds + 1e-8))
    return d_real + d_fake

def gan_generator_loss(fake_preds):
    """Generator wants: D(fake) → 1 (fool discriminator)"""
    return -np.mean(np.log(fake_preds + 1e-8))

# Simplified training loop concept
# for epoch in epochs:
#     # Train D: maximize log(D(real)) + log(1 - D(fake))
#     real_preds = discriminator(real_images)
#     fake_images = generator(noise)
#     fake_preds = discriminator(fake_images)
#     d_loss = gan_discriminator_loss(real_preds, fake_preds)
#     update(discriminator, d_loss)
#
#     # Train G: minimize log(1 - D(G(z))) ≈ maximize log(D(G(z)))
#     fake_images = generator(noise)
#     fake_preds = discriminator(fake_images)
#     g_loss = gan_generator_loss(fake_preds)
#     update(generator, g_loss)
```

---

<a name="64-diffusion-models"></a>
## 6.4 Diffusion Models

### 🧠 Real-World Analogy
Take a photo. Add a tiny bit of noise. Add more noise. Add more. Eventually it's pure static. Now train a model to *reverse* this — given static, generate the photo. That's a diffusion model.

### 📖 Concept Deep-Dive

```
Forward Process (destroy data — fixed, no learning):
  x₀ (real image) → x₁ (tiny noise) → x₂ → ... → xₜ (pure noise)
  At each step: xₜ = √(1-β)·xₜ₋₁ + √β·ε,  where ε ~ N(0, I)

Reverse Process (generate data — this is what we learn):
  Pure noise xₜ → ... → x₁ → x₀ (generated image)
  Model learns: given noisy image at step t, predict the noise added

Training:
  1. Take real image x₀
  2. Sample random timestep t and noise ε
  3. Create noisy image xₜ
  4. Train UNet to predict ε from (xₜ, t)
  5. Loss = ||ε - εθ(xₜ, t)||²

Inference:
  Start with pure noise xₜ
  Iteratively denoise using the learned model (1000 steps)
  Output: generated image x₀
```

### 🖼️ Diagram

```
Forward Process (add noise):
  Image → ░░░ → ░░░░░ → ░░░░░░░ → ████████ (pure noise)
  x₀      x₁     x₂       x₃        xₜ

Reverse Process (remove noise — LEARNED):
  ████████ → ░░░░░░░ → ░░░░░ → ░░░ → Image
  xₜ         xₜ₋₁      xₜ₋₂    x₁    x₀

Why better than GANs?
  ✓ Stable training (no adversarial game)
  ✓ Better coverage of data distribution (no mode collapse)
  ✓ Controllable with conditioning (text, class labels)
  ✗ Slow inference (many denoising steps)

Examples: DALL-E 2, Stable Diffusion, Midjourney, Imagen
```

### ⚠️ Common Misconceptions
- **"Diffusion models generate images instantly"** — they require many sequential denoising steps (1000 typical, 20-50 with DDIM)
- **"Diffusion is just denoising"** — the forward process is fixed; the reverse process is a learned generative model

### 📝 Quiz (7 MCQs)

1. **What does a diffusion model learn to predict?**
   **Answer:** The noise added to an image at each diffusion step — a denoising function.

2. **What is the forward process in diffusion?**
   **Answer:** Gradually adding Gaussian noise to data until it becomes pure noise (fixed schedule, no learning).

3. **Why are diffusion models considered more stable than GANs?**
   **Answer:** No adversarial game — just a straightforward denoising regression loss. No balance issues between two networks.

4. **What is the role of the UNet in diffusion models?**
   **Answer:** The denoising network — takes noisy image + timestep, predicts the noise. UNet's skip connections preserve spatial details.

5. **What is classifier-free guidance?**
   **Answer:** Training with and without conditioning (text), then at inference, extrapolating beyond the conditioned prediction to increase adherence to the text prompt.

6. **What is DDIM?**
   **Answer:** Denoising Diffusion Implicit Models — a faster sampling method that skips many intermediate steps (50 instead of 1000) with minimal quality loss.

7. **Latent diffusion (Stable Diffusion) works in:**
   *(A) Pixel space (B) Compressed latent space (C) Text space (D) Frequency space*
   **Answer:** (B) — Encodes images to a smaller latent space, runs diffusion there (much faster), then decodes.

### 💬 Interview Questions & Answers

**Q: What is the role of the UNet in diffusion models?**
**A:** The UNet is the denoising backbone. It takes a noisy image and the timestep as input, and predicts the noise that was added. The UNet architecture (encoder-decoder with skip connections) is ideal because: (1) the encoder captures high-level context, (2) skip connections preserve fine spatial details needed for pixel-level denoising, (3) it's fully convolutional, handling variable image sizes. Cross-attention layers inject text conditioning.

**Q: What is classifier-free guidance and how does it improve sample quality?**
**A:** During training, randomly drop the conditioning (text) with some probability (e.g., 10%). At inference, compute both conditioned ε_cond and unconditioned ε_uncond predictions. The guided prediction: ε_guided = ε_uncond + w · (ε_cond - ε_uncond), where w > 1 is the guidance scale. This pushes the model further in the direction of the condition, improving prompt adherence at the cost of some diversity. Higher w = more prompt-aligned but less diverse.

**Q: What is DDIM and how does it speed up sampling?**
**A:** DDIM (Denoising Diffusion Implicit Models) reformulates the reverse process as a deterministic mapping (not stochastic). It allows skipping steps — instead of 1000 sequential denoising steps, you can use 20-50 steps with a non-uniform schedule. The key insight: the same trained model works with different sampling schedules. DDIM reduces generation time from ~minutes to ~seconds.

### 💻 Code Snippet

```python
import numpy as np

def forward_diffusion(x0, t, beta_schedule):
    """Add noise to x0 at timestep t"""
    alpha_bar = np.prod(1 - beta_schedule[:t])
    epsilon = np.random.randn(*x0.shape)
    xt = np.sqrt(alpha_bar) * x0 + np.sqrt(1 - alpha_bar) * epsilon
    return xt, epsilon

def reverse_diffusion_step(xt, predicted_noise, t, beta_schedule):
    """One denoising step"""
    beta = beta_schedule[t]
    alpha = 1 - beta
    x_prev = (1 / np.sqrt(alpha)) * (xt - (beta / np.sqrt(1 - alpha)) * predicted_noise)
    if t > 0:
        x_prev += np.sqrt(beta) * np.random.randn(*xt.shape)
    return x_prev

# Simplified training step
# for x0 in dataloader:
#     t = random.randint(0, T-1)
#     xt, noise = forward_diffusion(x0, t, beta_schedule)
#     predicted_noise = unet(xt, t)
#     loss = MSE(noise, predicted_noise)
#     loss.backward()
```

---

## Quick Reference: Phase 6 Key Formulas

```
Autoencoder:    Loss = ||x - Decoder(Encoder(x))||²
VAE:            Loss = Reconstruction + KL(q(z|x) || p(z))
                KL = -0.5 · Σ(1 + log σ² - μ² - e^(log σ²))
                Reparameterization: z = μ + σ · ε
GAN:            min_G max_D E[log D(x)] + E[log(1 - D(G(z)))]
Diffusion:      Forward: xₜ = √ᾱₜ · x₀ + √(1-ᾱₜ) · ε
                Loss = ||ε - εθ(xₜ, t)||²
                DDIM: skip steps for faster sampling
```

---

*Each section follows: Analogy → Concept → Diagram → Misconceptions → Quiz → Interview Answers → Code*
