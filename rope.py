"""
RoPE (Rotary Position Embedding) Implementation in JAX
Author: Michio Sun
"""

import jax
import jax.numpy as jnp
from typing import Tuple
from einops import rearrange


# =============================================================================
# PART 1: Core RoPE Functions
# =============================================================================

def compute_frequencies(dim: int, max_seq_len: int, base: float = 10000.0) -> jnp.ndarray:
    """
    Compute the rotation frequencies for each dimension.

    Args:
        dim: Dimension of the embedding (must be even)
        max_seq_len: Maximum sequence length
        base: Base for the frequency computation (default: 10000)

    Returns:
        freqs: Array of shape (max_seq_len, dim // 2) containing the angles (θ * m)
               where θ depends on dimension and m is the position
    """
    # Step 1: Compute θ for each dimension pair (dim // 2 values)
    # // floor operation, if dim=3, freqs are 0, 1
    theta = 1 / (base ** (2 * jnp.arange(0, dim // 2) / dim))

    # Step 2: Compute position indices m = [0, 1, 2, ..., max_seq_len - 1]
    position = jnp.arange(0, max_seq_len)
    
    # Step 3: Return outer product: positions × θ (shape: max_seq_len, dim // 2)
    product = jnp.outer(position, theta)
    return product

def apply_rotary_embedding(x: jnp.ndarray, freqs: jnp.ndarray) -> jnp.ndarray:
    """
    Apply rotary position embedding to input tensor.

    Args:
        x: Input tensor of shape (batch, seq_len, num_heads, head_dim)
        freqs: Frequency tensor of shape (seq_len, head_dim // 2)

    Returns:
        Rotated tensor of same shape as x
    """
    # Step 1: Get cos and sin of frequencies
    cosines = jnp.cos(freqs)
    sines = jnp.sin(freqs)
    cosines = cosines[None, :, None, :]
    sines = sines[None, :, None, :]
    # Step 2: Reshape x to separate dimension pairs: (..., head_dim // 2, 2)
    x = rearrange(x, "b s n (d k) -> b s n d k", k=2)
    
    # Step 3: Apply rotation to each pair
    x1 = x[..., 0]
    x2 = x[..., 1]
    x1_new = x1 * cosines - x2 * sines
    x2_new = x1 * sines + x2 * cosines
    
    # Step 4: Reshape back to original shape
    x = jnp.stack([x1_new, x2_new], axis=-1)
    x = rearrange(x, "b s n d k -> b s n (d k)", k=2)
    return x


# =============================================================================
# PART 2: Self-Attention with RoPE
# =============================================================================

def rope_attention(
    query: jnp.ndarray,
    key: jnp.ndarray,
    value: jnp.ndarray,
    freqs: jnp.ndarray,
    mask: jnp.ndarray = None
) -> jnp.ndarray:
    """
    Compute self-attention with RoPE applied to queries and keys.

    Args:
        query: Shape (batch, seq_len, num_heads, head_dim)
        key: Shape (batch, seq_len, num_heads, head_dim)
        value: Shape (batch, seq_len, num_heads, head_dim)
        freqs: Shape (seq_len, head_dim // 2)
        mask: Optional attention mask of shape (seq_len, seq_len)

    Returns:
        Attention output of shape (batch, seq_len, num_heads, head_dim)
    """
    # Step 1: Apply RoPE to query and key (but NOT value!)
    query = apply_rotary_embedding(query, freqs)
    key = apply_rotary_embedding(key, freqs)
    # Step 2: Compute attention logits: (Q @ K^T / sqrt(d))
    attn_logits = jnp.einsum("b s n h, b t n h -> b n s t", query, key)/jnp.sqrt(query.shape[-1])
    # Step 3: Apply mask if provided
    if mask is not None:
        attn_logits = jnp.where(mask, attn_logits, -jnp.inf)

    # Step 4: Compute output: softmax(logits) @ V
    attn_weights = jax.nn.softmax(attn_logits, axis=-1) # over t (keys)
    attn = jnp.einsum("b n s t, b t n h -> b s n h", attn_weights, value)
    
    return attn



# =============================================================================
# TESTS - Run these to verify your implementation!
# =============================================================================

def test_frequency_shape():
    """Test that frequencies have correct shape."""
    dim, max_len = 64, 128
    freqs = compute_frequencies(dim, max_len)

    expected_shape = (max_len, dim // 2)
    assert freqs.shape == expected_shape, f"Expected {expected_shape}, got {freqs.shape}"
    print("✓ test_frequency_shape passed")


def test_frequency_values():
    """Test that frequency values are computed correctly."""
    dim, max_len = 4, 2
    freqs = compute_frequencies(dim, max_len, base=10000.0)

    # θ_0 = 1 / 10000^(0/4) = 1.0
    # θ_1 = 1 / 10000^(2/4) = 0.01
    # Position 0: [0 * 1.0, 0 * 0.01] = [0, 0]
    # Position 1: [1 * 1.0, 1 * 0.01] = [1.0, 0.01]
    expected = jnp.array([
        [0.0, 0.0],
        [1.0, 0.01]
    ])

    assert jnp.allclose(freqs, expected, atol=1e-6), f"Expected {expected}, got {freqs}"
    print("✓ test_frequency_values passed")


def test_rotary_embedding_shape():
    """Test that rotary embedding preserves shape."""
    batch, seq_len, num_heads, head_dim = 2, 16, 4, 64

    x = jax.random.normal(jax.random.PRNGKey(0), (batch, seq_len, num_heads, head_dim))
    freqs = compute_frequencies(head_dim, seq_len)

    rotated = apply_rotary_embedding(x, freqs)
    assert rotated.shape == x.shape, f"Shape mismatch: {rotated.shape} vs {x.shape}"
    print("✓ test_rotary_embedding_shape passed")


def test_rotary_embedding_position_zero():
    """Test that position 0 has no rotation (angle = 0)."""
    batch, seq_len, num_heads, head_dim = 1, 4, 1, 4

    x = jnp.ones((batch, seq_len, num_heads, head_dim))
    freqs = compute_frequencies(head_dim, seq_len)

    rotated = apply_rotary_embedding(x, freqs)

    # At position 0, all angles are 0, so cos=1, sin=0, and x should be unchanged
    assert jnp.allclose(rotated[0, 0], x[0, 0], atol=1e-6), "Position 0 should be unchanged"
    print("✓ test_rotary_embedding_position_zero passed")


def test_attention_shape():
    """Test that attention output has correct shape."""
    batch, seq_len, num_heads, head_dim = 2, 16, 4, 64
    key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)

    query = jax.random.normal(k1, (batch, seq_len, num_heads, head_dim))
    key_tensor = jax.random.normal(k2, (batch, seq_len, num_heads, head_dim))
    value = jax.random.normal(k3, (batch, seq_len, num_heads, head_dim))
    freqs = compute_frequencies(head_dim, seq_len)

    output = rope_attention(query, key_tensor, value, freqs)
    assert output.shape == query.shape, f"Shape mismatch: {output.shape} vs {query.shape}"
    print("✓ test_attention_shape passed")


def test_attention_causal_mask():
    """Test that causal masking works correctly."""
    batch, seq_len, num_heads, head_dim = 1, 4, 1, 8
    key = jax.random.PRNGKey(42)
    k1, k2, k3 = jax.random.split(key, 3)

    query = jax.random.normal(k1, (batch, seq_len, num_heads, head_dim))
    key_tensor = jax.random.normal(k2, (batch, seq_len, num_heads, head_dim))
    value = jax.random.normal(k3, (batch, seq_len, num_heads, head_dim))
    freqs = compute_frequencies(head_dim, seq_len)

    # Create causal mask (lower triangular)
    causal_mask = jnp.tril(jnp.ones((seq_len, seq_len)))

    output = rope_attention(query, key_tensor, value, freqs, mask=causal_mask)

    # The output should be valid (not NaN or Inf)
    assert jnp.all(jnp.isfinite(output)), "Output contains NaN or Inf"
    print("✓ test_attention_causal_mask passed")


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 50)
    print("Running RoPE Implementation Tests")
    print("=" * 50 + "\n")

    tests = [
        test_frequency_shape,
        test_frequency_values,
        test_rotary_embedding_shape,
        test_rotary_embedding_position_zero,
        test_attention_shape,
        test_attention_causal_mask,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except NotImplementedError as e:
            print(f"⏭ {test.__name__}: Not implemented yet")
        except AssertionError as e:
            print(f"✗ {test.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ {test.__name__}: Unexpected error - {e}")
            failed += 1

    print("\n" + "=" * 50)
    print(f"Results: {passed} passed, {failed} failed, {len(tests) - passed - failed} skipped")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    run_all_tests()
