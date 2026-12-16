# 02 – Transformer in NumPy

Goal: a small GPT-style transformer in pure NumPy with hand-written backprop, trained on the CPU.

## Scope
- Character-level tokenizer
- Token and positional embeddings (forward and backward)
- Causal multi-head self-attention (forward and backward)
- Transformer block: pre-LayerNorm, attention, MLP with GELU, residual connections
- Full model: stacked blocks, final LayerNorm, tied output layer, cross-entropy
- AdamW, learning-rate warmup + cosine decay, gradient clipping, checkpoints
- Text generation with temperature and top-k sampling

## Data
Tiny Shakespeare

## How to run
TBD

## Results
TBD

## Learnings
TBD