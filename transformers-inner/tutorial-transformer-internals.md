# Transformer Architecture Internals — Complete Tutorial

## For GenAI Engineers Who Build on Transformers Daily but Want to Understand the Machinery Underneath

> **Prerequisites:** Python, basic linear algebra (matrix multiplication), basic probability (softmax). No ML research background needed.
> **Time to complete:** 8–12 hours of focused study + coding
> **Outcome:** You'll understand every component of the transformer well enough to debug production issues, make informed architecture decisions, and implement a working GPT from scratch.

---

## Table of Contents

1. Why This Matters for You (Not Just Theory)
2. Tokenization — Where Everything Begins
3. Embeddings — From Tokens to Vectors
4. Positional Encoding — Teaching Order to Transformers
5. Self-Attention — The Core Innovation
6. Multi-Head Attention — Parallel Perspectives
7. Layer Normalization & Residual Connections — Training Stability
8. Feed-Forward Networks — The Transformer's Memory
9. Cross-Attention — How RAG Injects Context
10. Decoder-Only vs Encoder-Only vs Encoder-Decoder
11. Putting It All Together — Full Transformer Block
12. Hands-On: Implement a Mini-GPT from Scratch
13. What This Means for Your Production Systems

---

## 1. Why This Matters for You (Not Just Theory)

You use LLMs every day through APIs and frameworks. Why go deeper?

Because every production problem you'll encounter traces back to transformer internals:

- Your RAG pipeline retrieves irrelevant chunks → you need to understand embeddings and attention to diagnose whether the problem is retrieval quality, chunking strategy, or context window overflow.
- Your agent hallucinates despite having correct context → you need to understand how attention distributes across the context window and why information in the middle gets "lost."
- Your fine-tuned model forgets general capabilities → you need to understand how knowledge is stored in FFN layers and why LoRA targets specific weight matrices.
- Your multilingual system works in English but fails in Hindi → you need to understand tokenization and how BPE creates wildly different token counts across languages.
- You're choosing between a 7B and 70B model → you need to understand what scales with parameters (depth of reasoning, knowledge capacity) and what doesn't (instruction following is more about training data).

This isn't academic knowledge. It's the difference between being a framework consumer and being someone who can reason about the system.

---

## 2. Tokenization — Where Everything Begins

### The Problem

Neural networks work with numbers, not text. We need to convert text into a sequence of integers. But how?

**Option 1: Character-level.** Each character is a token. "Hello" → [H, e, l, l, o] → [72, 101, 108, 108, 111]. Problem: sequences become very long (a 1000-word document = ~5000 characters), and each character carries almost no semantic meaning. The model has to learn that 'c', 'a', 't' together mean a furry animal.

**Option 2: Word-level.** Each word is a token. "Hello world" → [Hello, world] → [4523, 8921]. Problem: vocabulary becomes enormous (English has 170,000+ words), rare words are unseen during training ("electroencephalography"), and you can't handle new words, misspellings, or morphological variations ("run", "running", "runner" are all different tokens with no shared representation).

**Option 3: Subword tokenization (the winner).** Split text into chunks that balance vocabulary size with sequence length. Common words stay whole ("the", "and"), less common words are split into meaningful pieces ("un" + "break" + "able"). This is what every modern LLM uses.

### Byte-Pair Encoding (BPE) — Step by Step

BPE is the most common subword tokenization algorithm. Here's exactly how it works:

**Training Phase (building the vocabulary):**

Start with a base vocabulary of individual characters (or bytes). Then iteratively merge the most frequent adjacent pair.

```
Training corpus: "low lower lowest low"

Step 0 — Start with characters:
Vocabulary: {l, o, w, e, r, s, t, ' '}
Tokenized: l o w ' ' l o w e r ' ' l o w e s t ' ' l o w

Step 1 — Count adjacent pairs:
  (l, o) appears 4 times  ← most frequent
  (o, w) appears 4 times
  (w, ' ') appears 2 times
  (w, e) appears 2 times
  ...
Merge (l, o) → create new token "lo"
Vocabulary: {l, o, w, e, r, s, t, ' ', lo}
Tokenized: lo w ' ' lo w e r ' ' lo w e s t ' ' lo w

Step 2 — Count again:
  (lo, w) appears 4 times  ← most frequent
Merge (lo, w) → "low"
Vocabulary: {l, o, w, e, r, s, t, ' ', lo, low}
Tokenized: low ' ' low e r ' ' low e s t ' ' low

Step 3 — Count again:
  (low, ' ') appears 3 times  ← most frequent
  (low, e) appears 2 times
Merge (low, ' ') → "low "
...and so on until desired vocabulary size is reached.
```

**Inference Phase (tokenizing new text):**

Apply the learned merge rules greedily. Find the longest matching tokens from the vocabulary.

**Key insight:** BPE creates a hierarchy. Common words like "the" become single tokens. Less common words like "transformer" might be split into "trans" + "former". Rare words like "defenestration" might be "de" + "fen" + "est" + "ration".

### tiktoken vs SentencePiece

**tiktoken** (used by OpenAI models): BPE operating on bytes (not Unicode characters). The base vocabulary is all 256 possible bytes. Handles any text including emoji, CJK characters, and binary data. GPT-4 uses ~100,000 merge rules on top of the byte vocabulary.

**SentencePiece** (used by Llama, Gemma, Mistral): Operates on Unicode characters. Uses either BPE or Unigram model. Treats the input as a raw stream — no pre-tokenization into words. Better handling of languages without spaces (Chinese, Japanese).

### Why Tokenization Matters for Your Production Systems

```python
import tiktoken

enc = tiktoken.encoding_for_model("gpt-4")

# English is efficient: ~1 token per word
english = "The transformer architecture processes input sequences in parallel"
print(f"English: {len(english.split())} words → {len(enc.encode(english))} tokens")
# English: 8 words → 8 tokens (roughly 1:1)

# Hindi is expensive: ~3-5 tokens per word
hindi = "ट्रांसफार्मर आर्किटेक्चर इनपुट सीक्वेंस को समानांतर में प्रोसेस करता है"
print(f"Hindi: {len(hindi.split())} words → {len(enc.encode(hindi))} tokens")
# Hindi: 10 words → 40+ tokens (roughly 4:1)

# Code is medium: operators and keywords are often single tokens
code = "def attention(Q, K, V): return softmax(Q @ K.T / sqrt(d_k)) @ V"
print(f"Code: {len(code)} chars → {len(enc.encode(code))} tokens")
```

**Production implications:**

1. **Cost:** You pay per token. Hindi queries cost 3-5x more than English queries for the same semantic content.
2. **Context window:** A 128K context window holds ~100K words of English but only ~25K words of Hindi.
3. **RAG chunking:** If your chunk boundary falls mid-token, the embedding for that chunk degrades. Always chunk on token boundaries, not character boundaries.
4. **Prompt optimization:** Verbose prompts waste tokens. "Please provide a comprehensive and detailed analysis of..." uses 9 tokens for what "Analyze:" achieves in 2.

### Code: Visualize Tokenization

```python
import tiktoken

enc = tiktoken.encoding_for_model("gpt-4")

def visualize_tokens(text):
    tokens = enc.encode(text)
    for token_id in tokens:
        token_text = enc.decode([token_id])
        print(f"  {token_id:>6} → '{token_text}'")
    print(f"  Total: {len(tokens)} tokens\n")

visualize_tokens("Transformer architecture is fascinating")
# Output:
#   47662 → 'Transform'
#      er → 'er'
#   18112 → ' architecture'
#     374 → ' is'
#   27387 → ' fascinating'
#   Total: 5 tokens

visualize_tokens("un" + "break" + "able")
# Notice how common subwords become single tokens
```

---

## 3. Embeddings — From Tokens to Vectors

### The Problem

We've converted text into a sequence of token IDs: [4532, 892, 1203, ...]. But token IDs are arbitrary integers — token 4532 isn't "closer to" token 4533 in any meaningful way. We need to represent tokens as dense vectors where the geometry captures meaning.

### The Embedding Layer

The embedding layer is literally a lookup table — a matrix of shape `(vocabulary_size, embedding_dimension)`.

```
Vocabulary size: 50,000 tokens
Embedding dimension: 768

Embedding matrix E: shape (50000, 768)

Token ID 4532 → Look up row 4532 of E → Get a 768-dimensional vector
                [0.023, -0.891, 0.447, ..., 0.112]
```

These vectors are learned during training. Initially random, they gradually organize so that semantically similar tokens end up near each other in the 768-dimensional space.

```python
import torch
import torch.nn as nn

# Create an embedding layer
vocab_size = 50000
embed_dim = 768
embedding = nn.Embedding(vocab_size, embed_dim)

# Look up embeddings for a sequence of token IDs
token_ids = torch.tensor([4532, 892, 1203, 7, 18923])  # 5 tokens
vectors = embedding(token_ids)  # shape: (5, 768)

# Each token is now a 768-dimensional vector
print(vectors.shape)  # torch.Size([5, 768])
```

### What the Embedding Captures

After training, the embedding space has geometric structure:

- Synonyms are close: vec("happy") ≈ vec("joyful")
- Analogies are parallelograms: vec("king") - vec("man") + vec("woman") ≈ vec("queen")
- Related concepts cluster: all programming language names cluster together

**Important distinction:** This is the token embedding layer inside the transformer, not the sentence-level embeddings you use for RAG (like text-embedding-3-small). Sentence embeddings are produced by running entire sentences through a model and extracting a pooled representation. Token embeddings are the input to the model — they capture individual token meaning before any context is applied.

---

## 4. Positional Encoding — Teaching Order to Transformers

### The Permutation Invariance Problem

Here's a critical insight: attention (which we'll cover next) treats its input as a SET, not a SEQUENCE. It doesn't care about order. Consider:

```
Sentence A: "The dog bit the man"
Sentence B: "The man bit the dog"
```

Both have identical tokens, just in different order. Without positional information, the transformer sees them as identical — which is catastrophically wrong.

This is fundamentally different from RNNs/LSTMs, which process tokens one by one and inherently know position. Transformers process all tokens simultaneously (which is why they're fast), but they sacrifice positional awareness.

### Solution: Add Position Information to Embeddings

Before feeding tokens into the transformer, we add a positional encoding to each token's embedding vector:

```
final_input = token_embedding + positional_encoding
```

The positional encoding has the same dimension as the embedding (768), so they can be added element-wise.

### Sinusoidal Positional Encoding (Original Transformer)

The original "Attention Is All You Need" paper used a fixed mathematical function:

```
PE(pos, 2i)     = sin(pos / 10000^(2i/d_model))
PE(pos, 2i + 1) = cos(pos / 10000^(2i/d_model))

Where:
  pos = position in the sequence (0, 1, 2, ...)
  i = dimension index (0, 1, 2, ..., d_model/2)
  d_model = embedding dimension (e.g., 768)
```

**Why sin/cos?** Because the model can learn to compute relative positions. For any fixed offset k, PE(pos+k) can be expressed as a linear function of PE(pos). This means the model can learn "token 5 is 3 positions after token 2" through linear transformations.

**Why different frequencies?** Low dimensions have low-frequency waves (change slowly across positions — capture long-range position). High dimensions have high-frequency waves (change rapidly — capture fine-grained position). Together, every position gets a unique encoding.

```python
import numpy as np

def sinusoidal_positional_encoding(max_len, d_model):
    """Generate sinusoidal positional encodings."""
    pe = np.zeros((max_len, d_model))
    position = np.arange(max_len)[:, np.newaxis]  # (max_len, 1)
    
    # Compute the division term: 10000^(2i/d_model)
    div_term = np.exp(
        np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model)
    )
    
    pe[:, 0::2] = np.sin(position * div_term)  # Even dimensions
    pe[:, 1::2] = np.cos(position * div_term)  # Odd dimensions
    
    return pe

# Generate encodings for 100 positions with 768 dimensions
pe = sinusoidal_positional_encoding(100, 768)
print(pe.shape)  # (100, 768) — each position has a unique 768-dim vector
```

### Learned Positional Embeddings (GPT-2, BERT)

Instead of fixed sin/cos, just learn a separate embedding table for positions:

```python
# Separate learned embedding for positions
position_embedding = nn.Embedding(max_sequence_length, embed_dim)

# Position IDs are simply 0, 1, 2, ..., seq_len-1
position_ids = torch.arange(seq_len)  # [0, 1, 2, ..., seq_len-1]

# Final input = token embedding + position embedding
input = token_embedding(token_ids) + position_embedding(position_ids)
```

**Limitation:** Fixed maximum sequence length. GPT-2 was trained with max 1024 positions, so it can't process position 1025. The position embedding for position 1025 simply doesn't exist.

### RoPE — Rotary Position Embedding (Llama, Mistral, Modern LLMs)

RoPE is the dominant approach in modern LLMs. Instead of adding position to the embedding, it rotates the query and key vectors based on position.

**The core idea:** Encode position by rotating pairs of dimensions. Two vectors at the same position have zero relative rotation; vectors at different positions have a rotation proportional to their distance.

```
For a 2D example:
  q_rotated = [q₁·cos(θ) - q₂·sin(θ),  q₁·sin(θ) + q₂·cos(θ)]
  
Where θ = position × base_frequency
```

**Why RoPE won:**

1. The attention score between two tokens depends only on their relative position, not absolute positions. This is more natural — "word 3 after the verb" matters more than "word at position 47."
2. Theoretically extrapolates to longer sequences than seen during training (though in practice, performance degrades and techniques like NTK-aware scaling or YaRN are needed).
3. No additional parameters — it's a deterministic function applied to Q and K.

**Context length and positional encoding:**

- Learned embeddings: Hard limit at training length (1024, 2048, etc.)
- Sinusoidal: Theoretically unlimited, but attention patterns don't generalize well
- RoPE: Trained at one length (e.g., 8K), can be extended to longer contexts (32K, 128K) using position interpolation or NTK-aware scaling. This is how Llama went from 4K to 128K context.

---

## 5. Self-Attention — The Core Innovation

This is the most important section. Everything else in the transformer is relatively standard neural network machinery. Self-attention is what makes transformers transformers.

### The Problem Attention Solves

Consider: "The animal didn't cross the street because **it** was too tired."

What does "it" refer to? "The animal." To resolve this, the model at position "it" needs to look back at "animal" and realize they're coreferent. In an RNN, this information has to travel through every intermediate step, degrading along the way. In a transformer, "it" can directly attend to "animal" regardless of distance.

**Self-attention lets every token look at every other token in the sequence and decide which ones are relevant.**

### The QKV Framework

Every token plays three roles simultaneously:

1. **Query (Q):** "What am I looking for?" — represents what information this token needs from other tokens.
2. **Key (K):** "What do I contain?" — represents what information this token offers to other tokens.
3. **Value (V):** "What information do I actually provide?" — the content that gets extracted if this token is deemed relevant.

Analogy: Think of a library database search.
- Query = your search terms ("books about attention mechanisms")
- Key = the metadata/tags on each book ("machine learning", "neural networks", "attention")
- Value = the actual book content

You compare your Query against every Key to find matches. Then you retrieve the Value of the matching items.

### The Math, Step by Step

Given an input sequence of n tokens, each represented as a d-dimensional vector:

```
Input X: shape (n, d)    — n tokens, each d-dimensional

Step 1: Create Q, K, V by multiplying with learned weight matrices
  Q = X × W_Q    — shape (n, d_k)
  K = X × W_K    — shape (n, d_k)
  V = X × W_V    — shape (n, d_v)
  
  Where W_Q, W_K are (d, d_k) and W_V is (d, d_v)
  Typically d_k = d_v = d / num_heads

Step 2: Compute attention scores (how much each token attends to each other)
  scores = Q × K^T    — shape (n, n)
  
  scores[i][j] = how much token i should attend to token j
  This is a dot product: high if Q_i and K_j point in similar directions

Step 3: Scale
  scores = scores / √d_k
  
  Why scale? Without scaling, dot products grow with dimension d_k.
  Large values → softmax becomes extremely peaked (one-hot-like) →
  gradients vanish → training breaks.
  Dividing by √d_k keeps variance ~1 regardless of dimension.

Step 4: Apply softmax (convert scores to probabilities)
  attention_weights = softmax(scores, dim=-1)    — shape (n, n)
  
  Each row sums to 1. Row i = probability distribution over all tokens,
  representing how much attention token i pays to each other token.

Step 5: Weighted sum of values
  output = attention_weights × V    — shape (n, d_v)
  
  For each token i: output_i = Σ_j (attention_weight[i][j] × V_j)
  Each token's output is a weighted average of all value vectors,
  where the weights are the attention probabilities.
```

### The Complete Formula

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

### Code Implementation

```python
import torch
import torch.nn.functional as F
import math

def self_attention(X, W_Q, W_K, W_V, mask=None):
    """
    Single-head self-attention.
    
    Args:
        X: Input tensor, shape (batch, seq_len, d_model)
        W_Q, W_K: Weight matrices, shape (d_model, d_k)
        W_V: Weight matrix, shape (d_model, d_v)
        mask: Optional attention mask
    
    Returns:
        output: shape (batch, seq_len, d_v)
        attention_weights: shape (batch, seq_len, seq_len)
    """
    # Step 1: Project to Q, K, V
    Q = X @ W_Q  # (batch, seq_len, d_k)
    K = X @ W_K  # (batch, seq_len, d_k)
    V = X @ W_V  # (batch, seq_len, d_v)
    
    d_k = Q.size(-1)
    
    # Step 2: Compute scaled attention scores
    # Q @ K^T → (batch, seq_len, seq_len)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    
    # Step 3: Apply mask (critical for decoder / autoregressive models)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    
    # Step 4: Softmax to get attention weights
    attention_weights = F.softmax(scores, dim=-1)
    
    # Step 5: Weighted sum of values
    output = torch.matmul(attention_weights, V)
    
    return output, attention_weights


# --- Example usage ---
batch_size = 1
seq_len = 4  # "The cat sat down"
d_model = 8  # small for illustration
d_k = d_v = 8

# Random input (in reality, these come from the embedding layer)
X = torch.randn(batch_size, seq_len, d_model)

# Learned projection weights
W_Q = torch.randn(d_model, d_k)
W_K = torch.randn(d_model, d_k)
W_V = torch.randn(d_model, d_v)

output, weights = self_attention(X, W_Q, W_K, W_V)

print("Attention weights (each row sums to 1):")
print(weights[0].detach().numpy().round(3))
# Example output:
# [[0.312, 0.189, 0.284, 0.215],   ← how much "The" attends to each token
#  [0.156, 0.403, 0.267, 0.174],   ← how much "cat" attends to each token
#  [0.221, 0.198, 0.352, 0.229],   ← how much "sat" attends to each token
#  [0.278, 0.213, 0.194, 0.315]]   ← how much "down" attends to each token
```

### Causal (Autoregressive) Masking

For language generation (GPT-style), each token should only attend to tokens before it — not future tokens. Otherwise the model would "cheat" during training by looking at the answer.

```python
def create_causal_mask(seq_len):
    """
    Creates a lower-triangular mask.
    Token i can only attend to tokens 0, 1, ..., i.
    """
    mask = torch.tril(torch.ones(seq_len, seq_len))
    return mask

mask = create_causal_mask(4)
print(mask)
# tensor([[1., 0., 0., 0.],    ← "The" can only see itself
#         [1., 1., 0., 0.],    ← "cat" can see "The" and itself
#         [1., 1., 1., 0.],    ← "sat" can see "The", "cat", and itself
#         [1., 1., 1., 1.]])   ← "down" can see everything before it

# When applied: positions with 0 get score -inf → softmax(−inf) = 0
# So those positions contribute zero to the output
```

### Intuition: What Attention Actually Learns

After training, attention heads develop interpretable patterns:

- **Positional heads:** Attend to the previous token, or the token 2 positions back. Useful for local syntax.
- **Syntactic heads:** Subject attends to its verb. Adjective attends to the noun it modifies.
- **Coreference heads:** Pronouns attend to their antecedents. "it" → "the animal."
- **Induction heads:** Pattern matching. If "A B" appeared earlier and now "A" appears again, attend to "B" to predict it will follow again.
- **Copy heads:** Attend to the exact tokens that should be copied to the output (important for code generation, quoting).

**The "lost in the middle" problem:** In long contexts, attention tends to focus on the beginning and end. Information in the middle gets lower attention weights and is more likely to be ignored. This is why RAG chunks placed in the middle of a long context are less likely to be used by the model. Place important context at the beginning or end of the prompt.

---

## 6. Multi-Head Attention — Parallel Perspectives

### Why One Attention Head Isn't Enough

A single attention head can only compute one set of attention weights. But language has multiple simultaneous relationships:

- Syntactic: "The **cat** that we saw yesterday **was** sleeping" — subject-verb agreement
- Semantic: "The **bank** by the **river**" — disambiguation
- Positional: "She **wrote** the letter **quickly**" — adverb modifying verb
- Coreference: "**She** told **her** friend that **she** was leaving" — pronoun resolution

One head might learn to track syntax. Another might track semantics. A third might handle coreference. Multi-head attention lets the model attend to information from different representation subspaces at different positions simultaneously.

### How Multi-Head Attention Works

Instead of one big attention computation with d_model dimensions, split into h smaller attention computations (heads), each with d_k = d_model / h dimensions.

```
d_model = 768, h = 12 heads → d_k = 768 / 12 = 64 dimensions per head

For each head i (i = 0, 1, ..., 11):
  Q_i = X × W_Q_i    — shape (seq_len, 64)
  K_i = X × W_K_i    — shape (seq_len, 64)
  V_i = X × W_V_i    — shape (seq_len, 64)
  head_i = Attention(Q_i, K_i, V_i)    — shape (seq_len, 64)

Concatenate all heads:
  concat = [head_0 | head_1 | ... | head_11]    — shape (seq_len, 768)

Final projection:
  output = concat × W_O    — shape (seq_len, 768)
  
  W_O is (768, 768) — projects concatenated heads back to model dimension
```

### Code Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Projection matrices for all heads (combined for efficiency)
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)
    
    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape
        
        # Step 1: Project to Q, K, V (all heads at once)
        Q = self.W_Q(x)  # (batch, seq_len, d_model)
        K = self.W_K(x)
        V = self.W_V(x)
        
        # Step 2: Reshape to separate heads
        # (batch, seq_len, d_model) → (batch, num_heads, seq_len, d_k)
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # Step 3: Compute attention for all heads simultaneously
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attention_weights = F.softmax(scores, dim=-1)
        context = torch.matmul(attention_weights, V)
        
        # Step 4: Concatenate heads
        # (batch, num_heads, seq_len, d_k) → (batch, seq_len, d_model)
        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )
        
        # Step 5: Final projection
        output = self.W_O(context)
        
        return output

# Example
mha = MultiHeadAttention(d_model=768, num_heads=12)
x = torch.randn(2, 10, 768)  # batch=2, seq_len=10, d_model=768
output = mha(x)
print(output.shape)  # torch.Size([2, 10, 768])
```

### Grouped-Query Attention (GQA) — What Modern LLMs Use

Llama 2/3, Mistral, and most modern LLMs use GQA instead of standard multi-head attention.

**The problem with standard MHA:** During generation, the KV cache stores all K and V tensors for every head at every position. With 32 heads and 128K context, this becomes enormous (tens of GB of memory).

**GQA solution:** Multiple query heads share the same K and V heads.

```
Standard MHA:  32 Q heads, 32 K heads, 32 V heads (1:1:1)
GQA:           32 Q heads,  8 K heads,  8 V heads (4:1:1)
MQA:           32 Q heads,  1 K head,   1 V head  (32:1:1)

GQA reduces KV cache by 4x with minimal quality loss.
```

**Why this matters for you:** When you're deploying a model and running into memory issues, understanding GQA helps you estimate KV cache requirements and choose the right model variant.

---

## 7. Layer Normalization & Residual Connections — Training Stability

These aren't flashy, but without them, transformers can't train at all.

### Residual Connections (Skip Connections)

Instead of just computing `output = f(input)`, compute `output = input + f(input)`.

```
x ──────────────┐
│               │
│  ┌──────────┐ │
└─▶│ Attention │ │
   └────┬─────┘ │
        │       │
        ▼       │
     output = attention(x) + x  ← add the original input back
```

**Why this is critical:**

1. **Gradient flow:** In deep networks (GPT-3 has 96 layers), gradients must flow backward through every layer. Without skip connections, gradients shrink exponentially (vanishing gradient problem). Skip connections provide a "highway" for gradients to flow directly to earlier layers.
2. **Learning residuals:** Each layer only needs to learn a small correction ("residual") on top of the identity function. This is easier than learning the full transformation from scratch.
3. **Feature preservation:** Information from early layers isn't destroyed by later layers — it's always available through the skip connection.

### Layer Normalization

Normalize the values across the feature dimension to have zero mean and unit variance:

```python
def layer_norm(x, gamma, beta, eps=1e-5):
    """
    x: shape (batch, seq_len, d_model)
    gamma, beta: learned parameters, shape (d_model,)
    """
    mean = x.mean(dim=-1, keepdim=True)     # Mean across features
    var = x.var(dim=-1, keepdim=True)        # Variance across features
    x_norm = (x - mean) / torch.sqrt(var + eps)  # Normalize
    return gamma * x_norm + beta             # Scale and shift (learnable)
```

**Why normalize?** Without normalization, activation magnitudes can explode or collapse across layers, especially in deep networks. LayerNorm ensures each layer receives inputs with consistent statistics.

### Pre-Norm vs Post-Norm

**Post-Norm (original transformer):**
```
x → Attention → Add(x) → LayerNorm → FFN → Add → LayerNorm → output
```

**Pre-Norm (GPT-2, GPT-3, Llama, most modern LLMs):**
```
x → LayerNorm → Attention → Add(x) → LayerNorm → FFN → Add → output
```

**Pre-Norm won** because it makes training more stable — the residual stream isn't passed through normalization, so gradients flow more cleanly through skip connections. Post-Norm can be unstable without careful learning rate warmup.

### RMSNorm (What Llama Uses)

RMSNorm (Root Mean Square Normalization) is a simplified version that drops the mean-centering:

```python
def rms_norm(x, gamma, eps=1e-8):
    """Simpler, faster than LayerNorm. Used by Llama, Mistral, etc."""
    rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + eps)
    return gamma * (x / rms)
```

About 10-15% faster than LayerNorm with empirically equal quality.

---

## 8. Feed-Forward Networks — The Transformer's Memory

### What the FFN Layer Is

After attention computes contextual representations, each token passes through a position-wise feed-forward network — the same network applied independently to each token position:

```python
def feed_forward(x, W1, b1, W2, b2):
    """
    Two-layer MLP applied to each token independently.
    
    x: shape (batch, seq_len, d_model)     e.g., (1, 100, 768)
    W1: shape (d_model, d_ff)              e.g., (768, 3072)  — expansion
    W2: shape (d_ff, d_model)              e.g., (3072, 768)  — compression
    """
    hidden = torch.relu(x @ W1 + b1)  # Expand: 768 → 3072
    output = hidden @ W2 + b2           # Compress: 3072 → 768
    return output
```

**The typical expansion ratio is 4x:** d_ff = 4 × d_model. So 768 → 3072 → 768.

### The FFN as Knowledge Storage

This is a crucial insight for understanding LLMs: **FFN layers are where the transformer stores factual knowledge.**

Research has shown:

- Each FFN layer acts like a key-value memory. The first layer (W1) maps inputs to "keys" — patterns the layer recognizes. The second layer (W2) maps to "values" — the associated knowledge.
- Specific factual knowledge (e.g., "The Eiffel Tower is in Paris") can be localized to specific neurons in specific FFN layers. This is called knowledge neuron identification.
- When you fine-tune a model, you're primarily updating the FFN weights — changing what knowledge is stored and how it's retrieved.
- LoRA works by adding low-rank updates to these weight matrices. It's essentially saying: "keep most of the existing knowledge, but modify a small subspace of it."

### SwiGLU Activation (Modern LLMs)

Modern transformers (Llama, Gemma, Mistral) use SwiGLU instead of ReLU:

```python
def swiglu_ffn(x, W1, W_gate, W2):
    """SwiGLU: Gated variant with better training dynamics."""
    gate = torch.sigmoid(x @ W_gate)  # Learned gate
    hidden = torch.silu(x @ W1) * gate  # SiLU activation × gate
    output = hidden @ W2
    return output
```

SwiGLU adds a gating mechanism that lets the network learn which features to activate. Empirically gives ~1-2% better quality than ReLU/GELU for the same compute budget.

### Mixture of Experts (MoE) — Scaling the FFN

Some models (Mixtral, GPT-4, Gemini) use MoE to scale the FFN without proportional compute increase:

```
Instead of one FFN with d_ff = 3072:
  Use 8 "expert" FFNs, each with d_ff = 3072
  A learned router selects the top-2 experts for each token
  
Total parameters: 8× more than dense model
Compute per token: Only 2× more (only 2 of 8 experts are active)
```

**Why this matters:** When someone says "Mixtral 8x7B," it means 8 expert networks of 7B parameters each. Total parameters: ~46B. But only ~12.9B parameters are active per token, so inference speed is closer to a 13B model while quality approaches a 46B dense model.

---

## 9. Cross-Attention — How RAG Injects Context

### Self-Attention vs Cross-Attention

In self-attention, Q, K, and V all come from the same sequence. In cross-attention, Q comes from one sequence and K, V come from another.

```
Self-attention:
  Q, K, V all from: the decoder's own representation
  "I'm looking at myself and my preceding tokens"

Cross-attention:
  Q from: the decoder (current sequence)
  K, V from: the encoder (external context)
  "I'm looking at external information to inform my generation"
```

### How This Relates to RAG

When you use RAG, the retrieved context is injected into the model's input. The model then uses its (self-)attention mechanism to decide which parts of the retrieved context are relevant to the current generation step.

In modern decoder-only architectures (GPT, Llama, Claude), there's no explicit cross-attention layer. Instead, the retrieved documents are prepended to the prompt:

```
[System prompt] [Retrieved Doc 1] [Retrieved Doc 2] [User Query]
     ↑                 ↑                ↑               ↑
  Positions 0-50    50-200           200-400         400-420
```

Self-attention then allows the tokens in the user query and generated response to attend to the tokens in the retrieved documents. This IS how RAG works at the attention level — the "cross" attention between query and documents happens through the self-attention mechanism because everything is in the same sequence.

```python
class CrossAttention(nn.Module):
    """
    Used in encoder-decoder models (T5, original Transformer).
    Q comes from decoder, K and V come from encoder output.
    """
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        
        self.W_Q = nn.Linear(d_model, d_model)  # Applied to decoder state
        self.W_K = nn.Linear(d_model, d_model)  # Applied to encoder output
        self.W_V = nn.Linear(d_model, d_model)  # Applied to encoder output
        self.W_O = nn.Linear(d_model, d_model)
    
    def forward(self, decoder_state, encoder_output):
        """
        decoder_state: (batch, target_len, d_model) — what we're generating
        encoder_output: (batch, source_len, d_model) — external context
        """
        Q = self.W_Q(decoder_state)   # From decoder
        K = self.W_K(encoder_output)  # From encoder (external context)
        V = self.W_V(encoder_output)  # From encoder (external context)
        
        # Attention computation is the same as self-attention from here
        # But Q has target_len positions, K/V have source_len positions
        # Result: (batch, target_len, source_len) attention matrix
        # Each generated token can attend to any position in the context
        
        # ... same scaled dot-product attention ...
        return output
```

### Why This Matters for RAG Design

Understanding cross-attention (and self-attention over concatenated sequences) explains several RAG behaviors:

1. **Chunk ordering matters:** Tokens attend more strongly to nearby context. Place the most relevant chunk closest to the query.
2. **Context window limits are real:** Attention computation is O(n²) in sequence length. More context = more compute per token.
3. **Retrieved noise hurts:** Every irrelevant chunk competes for attention. More context isn't always better — the model's attention gets diluted.
4. **Instruction positioning:** System instructions at the beginning get strong attention from all subsequent tokens. This is why system prompts go first.

---

## 10. Decoder-Only vs Encoder-Only vs Encoder-Decoder

### Three Architectures, Three Uses

```
ENCODER-ONLY (BERT, RoBERTa)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Input:  "The [MASK] sat on the mat"
        ↓ ↓ ↓ ↓ ↓ ↓ ↓ ↓
      [Bidirectional self-attention — every token sees every other token]
        ↓ ↓ ↓ ↓ ↓ ↓ ↓ ↓
Output: Contextual representation of EACH token

Use: Understanding, classification, embeddings, NER
Why: Bidirectional attention gives rich understanding but can't generate.
Still used: Sentence embeddings (SBERT), rerankers, classifiers.


DECODER-ONLY (GPT, Llama, Claude, Mistral)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Input:  "The cat sat on"
        ↓ ↓ ↓ ↓
      [Causal self-attention — each token only sees previous tokens]
        ↓ ↓ ↓ ↓
Output: "the" (next token prediction)

Use: Text generation, chat, code generation, reasoning
Why: Causal masking enables autoregressive generation. Scales well.
Dominates: All frontier LLMs (GPT-4, Claude, Llama, Gemini).


ENCODER-DECODER (T5, BART, original Transformer)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Input:  "Translate: The cat sat on the mat"
         ↓ ↓ ↓ ↓ ↓ ↓ ↓ ↓
       [Encoder: bidirectional self-attention on input]
         ↓ ↓ ↓ ↓ ↓ ↓ ↓ ↓
       Encoder output (rich representation of input)
                    ↓ (via cross-attention)
       [Decoder: causal self-attention + cross-attention to encoder]
         ↓ ↓ ↓
Output: "Le chat..." (generated token by token)

Use: Translation, summarization, seq-to-seq tasks
Why: Encoder understands input fully; decoder generates conditioned on it.
Status: Mostly superseded by decoder-only for general tasks.
```

### Why Decoder-Only Won

1. **Simplicity:** One architecture instead of two. Fewer hyperparameters. Simpler training pipeline.
2. **Scaling:** Decoder-only scales more predictably. Double the parameters, get predictably better quality (scaling laws).
3. **Generality:** With enough scale, decoder-only models can do everything — translation, summarization, classification, reasoning — without architectural changes. Just change the prompt.
4. **Training efficiency:** Simple next-token prediction objective. Every token in the training data provides a learning signal (the model predicts the next token at every position).

### When Encoder-Only Still Wins

**Embeddings and retrieval:** For generating sentence embeddings, you want bidirectional attention — the embedding of "bank" should depend on whether "river" or "money" appears nearby. Encoder-only models (BERT variants, E5, BGE) still dominate embedding quality because bidirectional attention produces richer representations than causal attention.

**Reranking:** Cross-encoder rerankers (like those based on BERT) jointly encode query + document with bidirectional attention. This captures fine-grained interactions that bi-encoder similarity search misses. That's why reranking after retrieval improves quality so much.

---

## 11. Putting It All Together — Full Transformer Block

A single transformer block (repeated N times to form the full model):

```
Input x (seq_len, d_model)
     │
     ▼
 ┌─ LayerNorm ──────────────┐
 │       │                   │
 │  Multi-Head Attention     │ (Pre-norm: normalize before attention)
 │       │                   │
 │       ▼                   │
 └─── Add (residual) ◄──────┘  x = x + attention(layernorm(x))
     │
     ▼
 ┌─ LayerNorm ──────────────┐
 │       │                   │
 │  Feed-Forward Network     │ (Pre-norm: normalize before FFN)
 │       │                   │
 │       ▼                   │
 └─── Add (residual) ◄──────┘  x = x + ffn(layernorm(x))
     │
     ▼
Output (seq_len, d_model)
```

**A complete GPT-style model:**

```
Token IDs → Token Embedding + Position Embedding
    → Transformer Block 1
    → Transformer Block 2
    → ...
    → Transformer Block N
    → Final LayerNorm
    → Linear projection to vocabulary size
    → Softmax → probability distribution over next token
```

**Scale reference:**

| Model | Blocks (N) | d_model | Heads | d_ff | Parameters |
|-------|-----------|---------|-------|------|------------|
| GPT-2 Small | 12 | 768 | 12 | 3072 | 124M |
| GPT-2 Large | 36 | 1280 | 20 | 5120 | 774M |
| Llama 3 8B | 32 | 4096 | 32 | 14336 | 8B |
| Llama 3 70B | 80 | 8192 | 64 | 28672 | 70B |

---

## 12. Hands-On: Implement a Mini-GPT from Scratch

This is a complete, working implementation. Every line is explained. You can train this on a small text corpus and generate text.

```python
"""
Mini-GPT: A complete GPT implementation in ~200 lines.
Trains on any text file and generates new text.

Based on Andrej Karpathy's nanoGPT, heavily commented for learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ─── HYPERPARAMETERS ─────────────────────────────────────────────
BATCH_SIZE = 32         # How many sequences to process in parallel
BLOCK_SIZE = 64         # Maximum context length (sequence length)
D_MODEL = 128           # Embedding dimension
NUM_HEADS = 4           # Number of attention heads
NUM_LAYERS = 4          # Number of transformer blocks
D_FF = 512              # Feed-forward hidden dimension (4 × d_model)
DROPOUT = 0.1           # Dropout rate for regularization
LEARNING_RATE = 3e-4    # Adam learning rate
MAX_STEPS = 5000        # Training steps
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# ─── DATA PREPARATION ────────────────────────────────────────────
# Load and tokenize text (character-level for simplicity)

# Use any text file. For learning, Shakespeare works well:
# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

with open('input.txt', 'r') as f:
    text = f.read()

# Character-level tokenizer (real models use BPE, but this
# demonstrates the same principles with simpler tokenization)
chars = sorted(set(text))
VOCAB_SIZE = len(chars)
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [char_to_idx[c] for c in s]
decode = lambda l: ''.join([idx_to_char[i] for i in l])

# Train/val split
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]


def get_batch(split):
    """Get a random batch of (input, target) pairs."""
    d = train_data if split == 'train' else val_data
    # Random starting positions
    ix = torch.randint(len(d) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([d[i:i+BLOCK_SIZE] for i in ix])
    # Target is the same sequence shifted by 1
    y = torch.stack([d[i+1:i+BLOCK_SIZE+1] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)


# ─── MODEL COMPONENTS ────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """Multi-head causal self-attention."""
    
    def __init__(self):
        super().__init__()
        self.d_k = D_MODEL // NUM_HEADS
        
        # Combined QKV projection for efficiency
        # Instead of 3 separate (d_model, d_model) matrices,
        # use one (d_model, 3*d_model) and split
        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL, bias=False)
        self.out_proj = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.dropout = nn.Dropout(DROPOUT)
        
        # Causal mask: lower triangular matrix
        # Registered as buffer (not a parameter — not trained)
        self.register_buffer(
            'mask',
            torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE))
                 .view(1, 1, BLOCK_SIZE, BLOCK_SIZE)
        )
    
    def forward(self, x):
        B, T, C = x.shape  # batch, seq_len, d_model
        
        # Project to Q, K, V simultaneously
        qkv = self.qkv(x)  # (B, T, 3*D_MODEL)
        q, k, v = qkv.chunk(3, dim=-1)  # Each: (B, T, D_MODEL)
        
        # Reshape for multi-head: (B, T, D_MODEL) → (B, NUM_HEADS, T, d_k)
        q = q.view(B, T, NUM_HEADS, self.d_k).transpose(1, 2)
        k = k.view(B, T, NUM_HEADS, self.d_k).transpose(1, 2)
        v = v.view(B, T, NUM_HEADS, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        # (B, NH, T, d_k) @ (B, NH, d_k, T) → (B, NH, T, T)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # Apply causal mask (prevent attending to future tokens)
        scores = scores.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        
        # Softmax → attention weights → weighted sum of values
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        # (B, NH, T, T) @ (B, NH, T, d_k) → (B, NH, T, d_k)
        out = attn @ v
        
        # Concatenate heads: (B, NH, T, d_k) → (B, T, D_MODEL)
        out = out.transpose(1, 2).contiguous().view(B, T, D_MODEL)
        
        # Final projection
        return self.out_proj(out)


class FeedForward(nn.Module):
    """Position-wise feed-forward network."""
    
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(D_MODEL, D_FF),   # Expand: 128 → 512
            nn.GELU(),                   # Activation (smoother than ReLU)
            nn.Linear(D_FF, D_MODEL),   # Compress: 512 → 128
            nn.Dropout(DROPOUT),
        )
    
    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """
    One transformer block = attention + FFN, with pre-norm and residuals.
    
    This is the unit that gets repeated NUM_LAYERS times.
    """
    
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D_MODEL)  # Pre-norm for attention
        self.attn = MultiHeadAttention()
        self.ln2 = nn.LayerNorm(D_MODEL)  # Pre-norm for FFN
        self.ffn = FeedForward()
    
    def forward(self, x):
        # Pre-norm + attention + residual
        x = x + self.attn(self.ln1(x))
        # Pre-norm + FFN + residual
        x = x + self.ffn(self.ln2(x))
        return x


# ─── FULL MODEL ──────────────────────────────────────────────────

class MiniGPT(nn.Module):
    """
    Complete GPT model.
    
    Architecture:
      Token embedding + Position embedding
      → N × TransformerBlock
      → LayerNorm
      → Linear projection → logits over vocabulary
    """
    
    def __init__(self):
        super().__init__()
        
        # Token embedding: vocab_size → d_model
        self.token_emb = nn.Embedding(VOCAB_SIZE, D_MODEL)
        
        # Learned positional embedding: position → d_model
        self.pos_emb = nn.Embedding(BLOCK_SIZE, D_MODEL)
        
        # Stack of transformer blocks
        self.blocks = nn.Sequential(
            *[TransformerBlock() for _ in range(NUM_LAYERS)]
        )
        
        # Final layer norm (applied after all blocks)
        self.ln_final = nn.LayerNorm(D_MODEL)
        
        # Language model head: project from d_model to vocabulary
        # This produces logits (unnormalized scores) for each token
        self.lm_head = nn.Linear(D_MODEL, VOCAB_SIZE, bias=False)
        
        # Weight tying: share weights between token embedding and LM head
        # This is standard practice — reduces parameters and improves quality
        # Intuition: the same space that maps tokens→vectors should map
        #            vectors→tokens
        self.lm_head.weight = self.token_emb.weight
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, idx, targets=None):
        """
        idx: token indices, shape (batch, seq_len)
        targets: target token indices, shape (batch, seq_len) or None
        
        Returns: logits, loss
        """
        B, T = idx.shape
        
        # Get embeddings
        tok_emb = self.token_emb(idx)                    # (B, T, D_MODEL)
        pos_emb = self.pos_emb(torch.arange(T, device=DEVICE))  # (T, D_MODEL)
        x = tok_emb + pos_emb                            # (B, T, D_MODEL)
        
        # Pass through transformer blocks
        x = self.blocks(x)                               # (B, T, D_MODEL)
        
        # Final norm and projection to vocabulary
        x = self.ln_final(x)                             # (B, T, D_MODEL)
        logits = self.lm_head(x)                         # (B, T, VOCAB_SIZE)
        
        # Compute loss if targets provided
        loss = None
        if targets is not None:
            # Reshape for cross-entropy
            logits_flat = logits.view(B * T, VOCAB_SIZE)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)
        
        return logits, loss
    
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40):
        """
        Autoregressive generation.
        
        idx: starting token indices, shape (1, seq_len)
        Generates one token at a time, appending to the sequence.
        """
        for _ in range(max_new_tokens):
            # Crop to last BLOCK_SIZE tokens (context window limit)
            idx_cond = idx[:, -BLOCK_SIZE:]
            
            # Get predictions
            logits, _ = self(idx_cond)
            
            # Only care about the last position's prediction
            logits = logits[:, -1, :]  # (B, VOCAB_SIZE)
            
            # Apply temperature (higher = more random, lower = more focused)
            logits = logits / temperature
            
            # Top-k sampling: zero out all but top k logits
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            
            # Convert to probabilities and sample
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to sequence
            idx = torch.cat([idx, next_token], dim=1)
        
        return idx


# ─── TRAINING ────────────────────────────────────────────────────

model = MiniGPT().to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

# Count parameters
num_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {num_params:,}")
# With these hyperparameters: ~800K parameters (tiny, but demonstrates all concepts)

for step in range(MAX_STEPS):
    # Get batch
    xb, yb = get_batch('train')
    
    # Forward pass
    logits, loss = model(xb, yb)
    
    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    # Print progress
    if step % 500 == 0:
        # Evaluate on validation set
        model.eval()
        val_losses = []
        for _ in range(10):
            xv, yv = get_batch('val')
            _, val_loss = model(xv, yv)
            val_losses.append(val_loss.item())
        model.train()
        print(f"Step {step:5d} | Train loss: {loss.item():.4f} | "
              f"Val loss: {sum(val_losses)/len(val_losses):.4f}")

# ─── GENERATION ──────────────────────────────────────────────────

model.eval()
start = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)  # Start with token 0
generated = model.generate(start, max_new_tokens=500)
print("\n--- Generated Text ---")
print(decode(generated[0].tolist()))
```

### What to Observe While Training

1. **Loss starts at ~4.0** (ln(vocab_size) — random guessing across ~60 characters).
2. **Loss drops quickly to ~2.5** — the model learns character frequencies ("e" is more common than "z").
3. **Loss drops slowly to ~1.5** — the model learns bigrams ("th", "he", "in") and common words.
4. **Loss plateaus around ~1.2-1.5** — limited by model size and character-level tokenization. Real models with BPE and more parameters go much lower.
5. **Generated text progresses:** random characters → plausible letter sequences → recognizable words → grammatical fragments → coherent (if repetitive) passages.

---

## 13. What This Means for Your Production Systems

Now that you understand the internals, here's how this knowledge translates to daily decisions:

### Debugging RAG Quality

- **Model ignores retrieved context:** Check if context is in the "lost in the middle" zone. Reorder chunks so the most relevant is first or last. Reduce total context length to increase attention density.
- **Hallucination despite correct context:** The FFN layers store training knowledge that can override context. Fine-tuning on "follow the context faithfully" examples helps. Or use a model instruction like "Only answer based on the provided context."
- **Inconsistent quality across languages:** Check token counts. If Hindi queries use 4x more tokens for the same semantic content, you're getting 4x less "thinking" per concept. Consider language-specific chunking strategies.

### Choosing Models

- **Context window isn't free:** Attention is O(n²). A 128K context model processing 128K tokens uses 16x more attention compute than the same model at 32K. Cost and latency scale accordingly.
- **Smaller models with good fine-tuning can beat larger general models:** If your use case is narrow, a 7B model fine-tuned on domain data (updating FFN knowledge) often outperforms a 70B general model.
- **GQA models are better for production:** They have smaller KV caches, meaning lower memory usage and faster inference at long context lengths.

### Optimizing Prompts

- **Token efficiency:** Every token costs compute through all layers. "Please provide a comprehensive, detailed, thorough analysis" uses 8 tokens where "Analyze thoroughly:" uses 3.
- **System prompt position matters:** Early tokens get the strongest attention gradient. Put critical instructions first.
- **Few-shot examples work because of induction heads:** The model learns patterns like "when input looks like X, output should look like Y" through attention heads that detect and copy patterns.

### Fine-Tuning Decisions

- **LoRA targets attention projections (Q, K, V, O matrices):** This adjusts HOW the model attends — which relationships it notices.
- **LoRA targets FFN layers (W1, W2):** This adjusts WHAT knowledge the model stores.
- **Target both for best results.** But if you must choose: attention LoRA for style/behavior changes, FFN LoRA for knowledge injection.

---

## Summary: The Complete Transformer Data Flow

```
"The cat sat down"
        │
        ▼
┌─ TOKENIZE ─────────────────────────┐
│  BPE splits into subword tokens    │
│  "The" → 464                       │
│  " cat" → 3797                     │
│  " sat" → 3290                     │
│  " down" → 1523                    │
│  → [464, 3797, 3290, 1523]         │
└────────────────────────────────────-┘
        │
        ▼
┌─ EMBED + POSITION ─────────────────┐
│  Token embedding: ID → 768-dim vec │
│  Position encoding: pos → 768-dim  │
│  Add them: input = tok + pos       │
│  Shape: (4, 768)                   │
└─────────────────────────────────────┘
        │
        ▼
┌─ TRANSFORMER BLOCK ×N ─────────────┐
│                                     │
│  ┌─ LayerNorm ────────────────┐    │
│  │ Normalize features          │    │
│  └──────┬─────────────────────┘    │
│         ▼                           │
│  ┌─ Multi-Head Attention ─────┐    │
│  │ Q = x·W_Q, K = x·W_K,     │    │
│  │ V = x·W_V                  │    │
│  │ scores = QK^T / √d_k       │    │
│  │ Apply causal mask           │    │
│  │ weights = softmax(scores)   │    │
│  │ output = weights · V        │    │
│  │ Concat heads, project       │    │
│  └──────┬─────────────────────┘    │
│         ▼                           │
│  x = x + attention_output (skip)   │
│         │                           │
│  ┌─ LayerNorm ────────────────┐    │
│  │ Normalize features          │    │
│  └──────┬─────────────────────┘    │
│         ▼                           │
│  ┌─ Feed-Forward Network ─────┐    │
│  │ hidden = GELU(x·W1 + b1)   │    │
│  │ output = hidden·W2 + b2    │    │
│  │ (768 → 3072 → 768)         │    │
│  └──────┬─────────────────────┘    │
│         ▼                           │
│  x = x + ffn_output (skip)        │
│                                     │
└─────────────────────────────────────┘
        │
        ▼
┌─ FINAL LAYERNORM ──────────────────┐
│  Normalize one last time           │
└──────┬─────────────────────────────┘
        ▼
┌─ LM HEAD ──────────────────────────┐
│  Linear(768 → vocab_size)          │
│  logits: score for every token     │
│  softmax → probability distribution│
│                                     │
│  P("the") = 0.12                   │
│  P("on")  = 0.08                   │
│  P(".")   = 0.15 ← sample this    │
│  ...                               │
└─────────────────────────────────────┘
        │
        ▼
    Next token: "."
    Append to sequence, repeat.
```

---

## Next Steps

You now understand every component of the transformer. To deepen this knowledge:

1. **Run the Mini-GPT code.** Train it. Watch loss curves. Generate text. Modify hyperparameters and observe the effect.
2. **Read Andrej Karpathy's "Let's build GPT"** with this tutorial as a companion. You'll understand every line.
3. **Visualize attention patterns.** Modify the code to output attention weights. Plot them. See which tokens attend to which.
4. **Read the original paper** ("Attention Is All You Need"). With this background, it's now accessible rather than intimidating.
5. **Move to Track 1.2 (Advanced RAG + GraphRAG)** with your new understanding of how attention, embeddings, and context windows actually work under the hood.
