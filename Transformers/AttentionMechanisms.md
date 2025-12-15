# Attention Mechanisms

## Introduction

Attention mechanisms revolutionized sequence-to-sequence learning by allowing models to focus on relevant parts of input when generating output, eliminating the bottleneck of encoding everything into a fixed-size vector.

## Evolution of Attention

### The Problem with RNN Encoder-Decoder
- **Information Bottleneck**: Entire input sequence compressed into single vector
- **Long Sequences**: Information loss in long sequences
- **Alignment Issues**: Difficult to align input and output positions

### Solution: Attention Mechanism
- **Dynamic Context**: Different context for each output position
- **Alignment**: Learn alignment between input and output
- **Interpretability**: Attention weights show model focus

## Types of Attention

### 1. Additive Attention (Bahdanau Attention)
```
e_ij = v^T tanh(W_h h_i + W_s s_j)
α_ij = softmax(e_ij)
c_j = Σ α_ij h_i
```

### 2. Multiplicative Attention (Luong Attention)
```
e_ij = h_i^T W s_j  (general)
e_ij = h_i^T s_j    (dot)
```

### 3. Self-Attention
- **Query, Key, Value**: All from same sequence
- **Applications**: Text understanding, image processing
- **Benefits**: Parallel computation, long-range dependencies

## Self-Attention Deep Dive

### Mathematical Formulation
```
Attention(Q,K,V) = softmax(QK^T / √d_k)V
```

### Components
- **Query (Q)**: What we're looking for
- **Key (K)**: What's available to match against
- **Value (V)**: The actual content to retrieve
- **Scaling Factor (√d_k)**: Prevents softmax saturation

### Computation Steps
1. **Compute Scores**: Q·K^T
2. **Scale**: Divide by √d_k
3. **Normalize**: Apply softmax
4. **Weight Values**: Multiply by V

## Multi-Head Attention

### Motivation
- **Different Subspaces**: Learn different types of relationships
- **Parallel Processing**: Multiple attention patterns simultaneously
- **Richer Representations**: Combine multiple perspectives

### Implementation
```
MultiHead(Q,K,V) = Concat(head_1,...,head_h)W^O
where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
```

### Benefits
- **Representation Learning**: Each head learns different aspects
- **Robustness**: Redundancy across heads
- **Specialization**: Heads can specialize in different tasks

## Attention Patterns

### Common Attention Patterns in BERT
1. **Attention to Next Token**: Simple bigram relationships
2. **Attention to Previous Token**: Dependency parsing patterns
3. **Attention to Same/Similar Words**: Coreference resolution
4. **Attention to Rare Words**: Focus on important entities
5. **Broad Attention**: Global context integration

### Attention Patterns in GPT
1. **Causal Attention**: Only attend to previous positions
2. **Local Patterns**: Focus on nearby tokens
3. **Global Patterns**: Long-range dependencies
4. **Copying Mechanisms**: Repeat previous content

## Variants and Improvements

### 1. Sparse Attention
- **Problem**: O(n²) complexity for long sequences
- **Solutions**:
  - Local attention windows
  - Strided attention patterns
  - Random sparse patterns

### 2. Linear Attention
- **Reformulation**: Avoid explicit computation of attention matrix
- **Complexity**: Reduce to O(n) with approximations
- **Trade-off**: Speed vs accuracy

### 3. Cross-Attention
- **Use Case**: Encoder-decoder architectures
- **Mechanism**: Decoder attends to encoder outputs
- **Applications**: Translation, summarization

## Interpretability

### Attention Visualization
- **Attention Maps**: Visualize attention weights
- **Head Analysis**: Different heads learn different patterns
- **Layer Analysis**: Attention patterns evolve through layers

### Limitations of Attention as Explanation
- **Not Always Interpretable**: High attention ≠ high importance
- **Multiple Valid Explanations**: Different attention patterns can yield same output
- **Post-hoc Analysis**: Attention computed after training

## Applications

### Natural Language Processing
- **Machine Translation**: Align source and target words
- **Text Summarization**: Focus on important sentences
- **Question Answering**: Locate relevant information

### Computer Vision
- **Image Captioning**: Focus on relevant image regions
- **Visual Question Answering**: Attend to relevant objects
- **Object Detection**: Spatial attention mechanisms

### Multimodal
- **Vision-Language**: Align visual and textual information
- **Speech Recognition**: Attend to relevant audio frames
- **Video Understanding**: Temporal attention patterns

## Implementation Considerations

### Computational Complexity
- **Time**: O(n²d) for sequence length n, dimension d
- **Space**: O(n²) for attention matrix storage
- **Optimization**: Various sparse attention patterns

### Memory Management
- **Gradient Checkpointing**: Trade computation for memory
- **Attention Chunking**: Process attention in smaller chunks
- **Mixed Precision**: Use FP16 for attention computation

## Interview Questions

### Basic Questions
1. What is the attention mechanism and why is it important?
2. How does self-attention differ from traditional attention?
3. Explain the query, key, value paradigm in attention.
4. What are the benefits of multi-head attention?

### Intermediate Questions
1. How do you compute self-attention step by step?
2. What are the computational complexities of attention?
3. Explain different types of attention patterns you might see.
4. How does attention help with interpretability?

### Advanced Questions
1. What are the limitations of attention mechanisms?
2. How do sparse attention methods work?
3. Explain the relationship between attention and memory mechanisms.
4. How would you optimize attention computation for very long sequences?

## Code Example

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ScaledDotProductAttention(nn.Module):
    def __init__(self, temperature):
        super().__init__()
        self.temperature = temperature
        
    def forward(self, q, k, v, mask=None):
        # q, k, v: [batch_size, num_heads, seq_len, d_k]
        attn = torch.matmul(q, k.transpose(-2, -1)) / self.temperature
        
        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)
            
        attn = F.softmax(attn, dim=-1)
        output = torch.matmul(attn, v)
        
        return output, attn

class MultiHeadAttention(nn.Module):
    def __init__(self, n_head, d_model, d_k, d_v, dropout=0.1):
        super().__init__()
        
        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v
        
        self.w_qs = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_ks = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_vs = nn.Linear(d_model, n_head * d_v, bias=False)
        self.fc = nn.Linear(n_head * d_v, d_model, bias=False)
        
        self.attention = ScaledDotProductAttention(temperature=d_k ** 0.5)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, q, k, v, mask=None):
        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head
        sz_b, len_q, len_k, len_v = q.size(0), q.size(1), k.size(1), v.size(1)
        
        # Pass through linear layers and separate different heads
        q = self.w_qs(q).view(sz_b, len_q, n_head, d_k).transpose(1, 2)
        k = self.w_ks(k).view(sz_b, len_k, n_head, d_k).transpose(1, 2)
        v = self.w_vs(v).view(sz_b, len_v, n_head, d_v).transpose(1, 2)
        
        # Apply attention
        output, attn = self.attention(q, k, v, mask=mask)
        
        # Concatenate heads and pass through final linear layer
        output = output.transpose(1, 2).contiguous().view(sz_b, len_q, -1)
        output = self.fc(output)
        output = self.dropout(output)
        
        return output, attn
```

---
[← Back to Transformers](./README.md)
