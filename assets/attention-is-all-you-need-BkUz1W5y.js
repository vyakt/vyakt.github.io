const n=`---
id: attention-is-all-you-need
title: "Attention Is All You Need: Understanding the Transformer Architecture"
heroImage: /images/lessons/attention.svg
description: How does a Transformer decide which words to use? Change one score and follow its effect on the output.
searchDescription: "Change a word’s attention score and follow the effect on a Transformer’s output. Work through queries, keys, values and the weighted sum in Python."
authors:
  - name: Arun Ayyar
    github: oldmonkABA
    affiliation: Pratyaksha
date: 2024-01-15
tags:
  - deep-learning
  - transformers
  - attention
  - nlp
---

# Attention Is All You Need: Understanding the Transformer Architecture

## Prerequisites

[Vectors and Matrices](/topic/vectors-matrices-article) · [Probability](/topic/probability-article)

## Intuition

### Which word matters here?

\`\`\`d3
{
  "width": 640,
  "height": 260,
  "code": "const box=d3.select(container);box.selectAll('*').remove();\\nbox.append('strong').text('Which word gets the most attention?');\\nconst words=['river','bank','loan'],values=[8,4,0],scores=[0,0,0];\\nconst output=box.append('p').attr('aria-live','polite');\\nconst rows=words.map((word,i)=>{\\n const row=box.append('label').style('display','grid').style('grid-template-columns','55px 1fr 65px').style('align-items','center').style('gap','10px').style('margin','20px 0');\\n row.append('span').text(word);\\n row.append('input').attr('aria-label',word+' score').attr('type','range').attr('min',-4).attr('max',4).attr('step',.01).property('value',0).style('width','100%').style('min-width',0).on('input',function(){scores[i]=+this.value;draw()});\\n const val=row.append('strong');\\n const bar=row.append('div').style('grid-column','2 / 3').style('height','8px').style('background','#098880');\\n return {val,bar};\\n});\\nfunction draw(){const e=scores.map(Math.exp),weights=e.map(n=>n/d3.sum(e));\\n rows.forEach(({val,bar},i)=>{const pct=weights[i]*100;val.text(pct.toFixed(1)+'%');bar.style('width',pct+'%')});\\n output.text('Scores '+scores.join(', ')+' · Weighted value '+d3.sum(weights.map((w,i)=>w*values[i])).toFixed(2));}\\ndraw();"
}
\`\`\`

Imagine reading “river bank”. Increase the score for river. The bar shows how much of the output now comes from that word.

We gave river, bank and loan the values 8, 4 and 0. At equal scores the result is their average, 4. These scores are yours to choose. A Transformer learns how to produce them from context.

The values in a real head are vectors.

## Mathematics

\`\`\`learninglab
{
  "kind": "attention"
}
\`\`\`

### Read the graph

Three words have scores of 0, 0 and 0. Exponentiating gives three ones. Each word receives a third of the weight.

Set the first score to about 0.69. Its exponential is close to 2. The first weight is now $2/(2+1+1)=0.5$. The other two words share the remaining half.

### How a head finds a match

Each token supplies a **query**. We compare that query with each **key** using a dot product. Divide each score by the square root of the key dimension. This keeps large dot products from making the softmax too sharp.

Softmax turns each row of scores into weights that add up to one. Multiply those weights by the **values** to get the output for that query.

$$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$$

Here $Q$, $K$ and $V$ hold the queries, keys and values. Each key has $d_k$ components.

### Multiple heads

Each head learns its own projections. The model concatenates their outputs and learns how to combine them.

$$\\text{MultiHead}(Q, K, V) = \\text{Concat}(\\text{head}_1, ..., \\text{head}_h)W^O$$

## In Practice

### Encoder-Decoder Structure

The original Transformer follows an **encoder-decoder** architecture:

**Encoder** (left side):
- Processes the input sequence
- Stack of N=6 identical layers
- Each layer: Multi-Head Self-Attention → Feed-Forward Network

**Decoder** (right side):
- Generates the output sequence autoregressively
- Stack of N=6 identical layers
- Each layer: Masked Self-Attention → Cross-Attention → Feed-Forward Network

### Positional Encoding

Since Transformers have no recurrence, we must inject position information. The paper uses **sinusoidal positional encodings**:

$$PE_{(pos, 2i)} = \\sin\\left(\\frac{pos}{10000^{2i/d_{model}}}\\right)$$
$$PE_{(pos, 2i+1)} = \\cos\\left(\\frac{pos}{10000^{2i/d_{model}}}\\right)$$

This allows the model to:
1. Learn to attend to **relative positions** (since $PE_{pos+k}$ can be represented as a linear function of $PE_{pos}$)
2. Extrapolate to sequence lengths not seen during training



### Feed-Forward Networks

Each layer includes a position-wise feed-forward network:

$$\\text{FFN}(x) = \\max(0, xW_1 + b_1)W_2 + b_2$$

This is applied identically to each position, providing:
- **Non-linearity** (via ReLU)
- **Increased capacity** (inner dimension is typically 4× the model dimension)

### Layer Normalization & Residual Connections

Every sub-layer uses:
1. **Residual connection**: $x + \\text{Sublayer}(x)$
2. **Layer normalization**: $\\text{LayerNorm}(x + \\text{Sublayer}(x))$

This enables training very deep networks by:
- Allowing gradients to flow directly through skip connections
- Stabilizing activations at each layer

### Self-Attention (Encoder)

In the encoder, all queries, keys, and values come from the same sequence:
- Each position can attend to all positions in the input
- Captures bidirectional context

### Masked Self-Attention (Decoder)

In the decoder, we use **causal masking** to prevent attending to future positions:
- Position $i$ can only attend to positions $\\leq i$
- Essential for autoregressive generation



### Cross-Attention (Decoder)

The decoder also has **cross-attention** layers:
- Queries come from the decoder
- Keys and values come from the encoder output
- Allows the decoder to "look at" the encoded input

### Parallelization

During training, a Transformer can process all positions in a layer in parallel. Generating a sequence one token at a time still requires sequential steps.
- RNN: $O(n)$ sequential operations
- Transformer: $O(1)$ sequential operations (with $O(n^2)$ parallelizable work)

This enables efficient training on modern GPUs/TPUs.

### Attention Complexity

The self-attention operation has complexity $O(n^2 \\cdot d)$:
- $n$ = sequence length
- $d$ = model dimension

For very long sequences, this becomes a bottleneck, leading to variants like:
- **Sparse Attention** (Longformer, BigBird)
- **Linear Attention** (Performers, Linear Transformers)
- **Flash Attention** (memory-efficient exact attention)

## Implementation

### Verify the three weights

\`\`\`python
import numpy as np

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Compute scaled dot-product attention.

    Args:
        Q: Queries (batch, seq_len, d_k)
        K: Keys (batch, seq_len, d_k)
        V: Values (batch, seq_len, d_v)

    Returns:
        Attention output and attention weights
    """
    d_k = Q.shape[-1]

    # Compute attention scores
    scores = np.matmul(Q, K.swapaxes(-2, -1)) / np.sqrt(d_k)

    if mask is not None:
        scores = scores + mask

    # Apply softmax to get attention weights
    attention_weights = softmax(scores, axis=-1)

    # Weighted sum of values
    output = np.matmul(attention_weights, V)

    return output, attention_weights

def softmax(x, axis=-1):
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)
Q = np.array([[1.]])
K = np.array([[np.log(2)], [0.], [0.]])
V = np.array([[8.], [4.], [0.]])
print(scaled_dot_product_attention(Q, K, V))
\`\`\`

### Combine heads and apply a mask

\`\`\`python
import numpy as np

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Compute scaled dot-product attention.

    Args:
        Q: Queries (batch, seq_len, d_k)
        K: Keys (batch, seq_len, d_k)
        V: Values (batch, seq_len, d_v)

    Returns:
        Attention output and attention weights
    """
    d_k = Q.shape[-1]

    # Compute attention scores
    scores = np.matmul(Q, K.swapaxes(-2, -1)) / np.sqrt(d_k)

    if mask is not None:
        scores = scores + mask

    # Apply softmax to get attention weights
    attention_weights = softmax(scores, axis=-1)

    # Weighted sum of values
    output = np.matmul(attention_weights, V)

    return output, attention_weights

def softmax(x, axis=-1):
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def create_causal_mask(seq_len):
    """
    Create a causal attention mask.
    Returns a matrix where mask[i,j] = -inf if j > i, else 0
    """
    mask = np.triu(np.ones((seq_len, seq_len)) * float('-inf'), k=1)
    return mask

class MultiHeadAttention:
    def __init__(self, d_model, num_heads):
        self.num_heads = num_heads
        self.d_model = d_model
        self.d_k = d_model // num_heads

        # Projection matrices
        self.W_q = np.random.randn(d_model, d_model) * 0.02
        self.W_k = np.random.randn(d_model, d_model) * 0.02
        self.W_v = np.random.randn(d_model, d_model) * 0.02
        self.W_o = np.random.randn(d_model, d_model) * 0.02

    def split_heads(self, x):
        """Split the last dimension into (num_heads, d_k)"""
        batch_size, seq_len, _ = x.shape
        x = x.reshape(batch_size, seq_len, self.num_heads, self.d_k)
        return x.transpose(0, 2, 1, 3)  # (batch, heads, seq_len, d_k)

    def forward(self, Q, K, V, mask=None):
        # Linear projections
        Q = np.matmul(Q, self.W_q)
        K = np.matmul(K, self.W_k)
        V = np.matmul(V, self.W_v)

        # Split into multiple heads
        Q = self.split_heads(Q)
        K = self.split_heads(K)
        V = self.split_heads(V)

        # Scaled dot-product attention for each head
        attention_output, _ = scaled_dot_product_attention(Q, K, V, mask)

        # Concatenate heads
        batch_size, _, seq_len, _ = attention_output.shape
        attention_output = attention_output.transpose(0, 2, 1, 3)
        attention_output = attention_output.reshape(batch_size, seq_len, self.d_model)

        # Final linear projection
        output = np.matmul(attention_output, self.W_o)
        return output

np.random.seed(7)
x = np.random.randn(1, 3, 8)
print(MultiHeadAttention(8, 2).forward(x, x, x, create_causal_mask(3)).shape)
\`\`\`

### Add position information

\`\`\`python
import numpy as np
def positional_encoding(max_len, d_model):
    """
    Generate sinusoidal positional encodings.

    Args:
        max_len: Maximum sequence length
        d_model: Model dimension

    Returns:
        Positional encoding matrix (max_len, d_model)
    """
    pe = np.zeros((max_len, d_model))
    position = np.arange(max_len)[:, np.newaxis]

    # Compute the div_term
    div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))

    # Apply sin to even indices, cos to odd indices
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)

    return pe

# Visualize positional encodings
pe = positional_encoding(100, 512)
print(f"Positional encoding shape: {pe.shape}")
print(f"First position encoding (first 10 dims): {pe[0, :10]}")
\`\`\`

## Test Yourself

\`\`\`quiz
{
  "id": "attention-quiz",
  "title": "Check your prediction",
  "description": "Try the calculation before you check the answer.",
  "passingScore": 65,
  "feedbackOnPass": "Try a different setting in the chart.",
  "feedbackOnFail": "Change the slider and check the calculation.",
  "questions": [
    {
      "id": "attention-calculation",
      "type": "multiple-choice",
      "question": "If a head gives weights 0.5, 0.25 and 0.25 to values 8, 4 and 0, what does it return?",
      "options": [
        "4",
        "5",
        "6"
      ],
      "correctAnswer": 1,
      "explanation": "The weighted sum is 4 + 1 + 0."
    },
    {
      "id": "scale",
      "type": "multiple-choice",
      "question": "Why divide scores by the square root of the key dimension?",
      "options": [
        "To control score size",
        "To shorten the input",
        "To remove the keys"
      ],
      "correctAnswer": 0,
      "explanation": "Large scores can concentrate almost all weight on one word."
    },
    {
      "id": "heads",
      "type": "multiple-choice",
      "question": "Why use several heads?",
      "options": [
        "To remove all masks",
        "To fix the sequence length",
        "To learn different projections"
      ],
      "correctAnswer": 2,
      "explanation": "Each head learns its own projections."
    },
    {
      "id": "position",
      "type": "multiple-choice",
      "question": "What tells the original Transformer about word order?",
      "options": [
        "The vocabulary size",
        "Positional encoding",
        "The batch size"
      ],
      "correctAnswer": 1,
      "explanation": "The positional signal identifies where a token occurs."
    }
  ]
}
\`\`\`

## Summary

Three words have scores of 0, 0 and 0. Exponentiating gives three ones. Each word receives a third of the weight.

Set the first score to about 0.69. Its exponential is close to 2. The first weight is now $2/(2+1+1)=0.5$. The other two words share the remaining half.

## Glossary

- **Query**. The vector a token uses to look for matches.
- **Key**. The vector compared with a query to compute a score.

## References

Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

## Related Concepts

Start with [vector dot products](/topic/vectors-matrices-article) to see how a query matches a key. Compare the normalized weights with the probabilities in [multiclass classification](/topic/multiclass-article).
`;export{n as default};
