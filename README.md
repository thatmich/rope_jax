# RoPE (Rotary Position Embedding) in JAX

A minimal implementation of Rotary Position Embedding for transformer attention.

## Usage

```python
from rope import compute_frequencies, apply_rotary_embedding, rope_attention

# Compute position-dependent rotation angles
freqs = compute_frequencies(dim=64, max_seq_len=128)

# Apply RoPE to queries and keys, then compute attention
output = rope_attention(query, key, value, freqs, mask=causal_mask)
```

## Run Tests

```bash
uv run python rope.py
```
