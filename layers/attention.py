"""Attention with the fused kernel, which never stores the N x N scores: memory is linear in N."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    """Multi-head self-attention over the token axis, [B, N, D] -> [B, N, D].

    The only self-attention in the repository: PatchTST uses it over patches, iTransformer over
    variables. `dropout` acts on the attention weights; `MixerBlock` applies another one after every
    mixer.
    """

    # The fused CUDA kernels fail on larger batches.
    MAX_SEQUENCES = 65535
    # From this many attention weights in one call, the dropout of torch 2.3 drops other weights in
    # backward than in forward, and the gradients are wrong.
    MAX_WEIGHTS = 2**32

    def __init__(self, d_model, n_heads, causal=False, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.causal = causal
        self.dropout = dropout
        self.proj_in = nn.Linear(d_model, 3 * d_model)
        self.proj_out = nn.Linear(d_model, d_model)

    def sequences_per_call(self, N):
        """Largest batch of sequences of N tokens that stays within both limits."""
        size = (self.MAX_WEIGHTS - 1) // (self.n_heads * N * N)
        assert size > 0, f'{N} tokens are too many for one call of the fused kernel'
        return min(self.MAX_SEQUENCES, size)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = (
            self.proj_in(x).view(B, N, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
        )
        dropout = self.dropout if self.training else 0.0
        y = torch.cat(
            [
                F.scaled_dot_product_attention(*part, dropout_p=dropout, is_causal=self.causal)
                for part in zip(*(t.split(self.sequences_per_call(N)) for t in (q, k, v)))
            ]
        )
        return self.proj_out(y.transpose(1, 2).reshape(B, N, D))


class CrossAttention(nn.Module):
    """Multi-head attention of tokens `x` over tokens `y`, [B, Q, D], [B, N, D] -> [B, Q, D].

    Used by U-Cast. `dropout` acts on the attention weights, as in `SelfAttention`.
    """

    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads, self.dropout = n_heads, dropout
        self.proj_query = nn.Linear(d_model, d_model)
        self.proj_key = nn.Linear(d_model, d_model)
        self.proj_value = nn.Linear(d_model, d_model)
        self.proj_out = nn.Linear(d_model, d_model)

    def forward(self, x, y):
        q, k, v = (
            proj(t).unflatten(-1, (self.n_heads, -1)).transpose(1, 2)
            for proj, t in ((self.proj_query, x), (self.proj_key, y), (self.proj_value, y))
        )
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        return self.proj_out(out.transpose(1, 2).flatten(2))
