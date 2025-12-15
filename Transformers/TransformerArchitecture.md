# Transformer Architecture

## Introduction

The Transformer architecture, introduced in "Attention Is All You Need" (Vaswani et al., 2017), revolutionized deep learning by replacing recurrent layers with self-attention mechanisms.

## Key Innovation: Self-Attention

### Problems with RNNs/LSTMs
- **Sequential Processing**: Cannot parallelize computation
- **Long-term Dependencies**: Information degrades over long sequences
- **Computational Inefficiency**: Slow training on long sequences

### Solution: Self-Attention
- **Parallel Processing**: All positions processed simultaneously
- **Direct Connections**: Any position can directly attend to any other position
- **Scalability**: Efficient for long sequences

## Transformer Architecture

### Overall Structure
```
Input → Input Embedding + Positional Encoding → Encoder → Decoder → Output
```

### Encoder Stack
- **6 identical layers** (in original paper)
- Each layer has two sub-layers:
  1. **Multi-Head Self-Attention**
  2. **Position-wise Feed-Forward Network**
- **Residual connections** around each sub-layer
- **Layer normalization** after each sub-layer

### Decoder Stack
- **6 identical layers**
- Each layer has three sub-layers:
  1. **Masked Multi-Head Self-Attention**
  2. **Multi-Head Attention** over encoder output
  3. **Position-wise Feed-Forward Network**
- **Residual connections** and **layer normalization**

## Multi-Head Attention

### Self-Attention Mechanism
```
Attention(Q,K,V) = softmax(QK^T / √d_k)V
```

Where:
- **Q (Query)**: What information we're looking for
- **K (Key)**: What information is available
- **V (Value)**: The actual information content
- **d_k**: Dimension of key vectors (for scaling)

### Multi-Head Attention
```
MultiHead(Q,K,V) = Concat(head_1,...,head_h)W^O
where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
```

#### Benefits of Multiple Heads
- **Different Representation Subspaces**: Each head learns different types of relationships
- **Parallel Processing**: Heads computed independently
- **Richer Representations**: Combine multiple attention patterns

## Positional Encoding

### Problem
- Self-attention is **permutation invariant**
- No inherent notion of sequence order
- Need to inject positional information

### Solution: Positional Encoding
```
PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

### Properties
- **Deterministic**: Same position always gets same encoding
- **Relative Positions**: Model can learn to attend to relative positions
- **Extrapolation**: Can handle sequences longer than training data

## Feed-Forward Networks

### Structure
```
FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
```

### Characteristics
- **Position-wise**: Applied to each position separately
- **Two Linear Transformations**: With ReLU activation between
- **Dimension**: Typically 4x the model dimension

## Key Components Deep Dive

### Layer Normalization
```
LayerNorm(x) = γ * (x - μ) / σ + β
```
- **Stabilizes Training**: Normalizes inputs to each layer
- **Faster Convergence**: Reduces internal covariate shift

### Residual Connections
```
Output = LayerNorm(x + Sublayer(x))
```
- **Gradient Flow**: Helps with vanishing gradients
- **Identity Mapping**: Allows layers to learn refinements

### Masked Attention (Decoder)
- **Causal Masking**: Prevents attending to future positions
- **Training Efficiency**: Enables parallel training despite autoregressive generation

## Transformer Variants

### Encoder-Only (BERT-style)
- **Bidirectional**: Can attend to both past and future
- **Use Cases**: Classification, understanding tasks
- **Training**: Masked language modeling

### Decoder-Only (GPT-style)
- **Autoregressive**: Only attends to past positions
- **Use Cases**: Text generation, completion
- **Training**: Next token prediction

### Encoder-Decoder (T5-style)
- **Full Architecture**: Both encoder and decoder
- **Use Cases**: Translation, summarization
- **Training**: Various text-to-text tasks

## Mathematical Foundations

### Attention Computation Complexity
- **Time Complexity**: O(n²·d) where n is sequence length, d is dimension
- **Space Complexity**: O(n²) for attention matrix
- **Bottleneck**: Quadratic scaling with sequence length

### Scaling Laws
- **Model Size**: Performance scales with parameters
- **Data Size**: More data generally improves performance
- **Compute**: More training compute leads to better models

## Training Techniques

### Pre-training Objectives
1. **Masked Language Modeling (MLM)**: Predict masked tokens
2. **Next Sentence Prediction (NSP)**: Predict if sentences follow each other
3. **Autoregressive LM**: Predict next token
4. **Denoising**: Reconstruct corrupted text

### Optimization
- **Adam Optimizer**: Adaptive learning rates
- **Learning Rate Scheduling**: Warmup then decay
- **Gradient Clipping**: Prevent exploding gradients

## Advantages of Transformers

### Computational
- **Parallelization**: All positions processed simultaneously
- **Hardware Efficiency**: Better GPU/TPU utilization
- **Scalability**: Can handle very long sequences

### Modeling
- **Long-range Dependencies**: Direct connections between distant positions
- **Interpretability**: Attention weights show what model focuses on
- **Transfer Learning**: Pre-trained models adapt well to new tasks

## Limitations

### Computational
- **Memory Usage**: O(n²) memory for attention
- **Long Sequences**: Quadratic scaling becomes prohibitive

### Architectural
- **Inductive Biases**: Less built-in structure compared to CNNs/RNNs
- **Data Requirements**: Need large amounts of training data

## Applications

### Natural Language Processing
- **Machine Translation**: Google Translate
- **Text Summarization**: News article summaries
- **Question Answering**: Reading comprehension systems
- **Language Generation**: GPT models

### Computer Vision
- **Image Classification**: Vision Transformer (ViT)
- **Object Detection**: DETR
- **Image Generation**: DALL-E

### Multimodal
- **Vision-Language**: CLIP, DALL-E
- **Speech**: Whisper
- **Code**: GitHub Copilot

## Interview Questions

### Basic Questions
1. What is the main innovation of the Transformer architecture?
2. Explain self-attention in simple terms.
3. Why do we need positional encoding in Transformers?
4. What are the differences between encoder and decoder in Transformers?

### Intermediate Questions
1. How does multi-head attention work and why is it beneficial?
2. Explain the role of residual connections and layer normalization.
3. What is masked attention and when is it used?
4. Compare Transformer complexity with RNNs.

### Advanced Questions
1. How do different Transformer variants (BERT, GPT, T5) differ in architecture?
2. What are the computational bottlenecks of Transformers and how to address them?
3. Explain the scaling laws for Transformer models.
4. How do you adapt Transformers for computer vision tasks?

## Code Example (Simplified)

```python
import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # Linear transformations and split into heads
        Q = self.W_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores.masked_fill_(mask == 0, -1e9)
            
        attention_weights = torch.softmax(scores, dim=-1)
        attention_output = torch.matmul(attention_weights, V)
        
        # Concatenate heads
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )
        
        return self.W_o(attention_output)
```

---
[← Back to Transformers](./README.md)
