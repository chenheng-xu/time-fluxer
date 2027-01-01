"""The fluxer, a gated global convolution over tokens, and its static kernels."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

KERNEL_INIT_STD = 0.02  # standard deviation of every static kernel at the start of training


class ExplicitKernel(nn.Module):
    """One free parameter per token offset and channel, [1, N, D]: N * D parameters."""

    def __init__(self, num_tokens, d_model):
        super().__init__()
        self.weight = nn.Parameter(KERNEL_INIT_STD * torch.randn(1, num_tokens, d_model))

    def forward(self, N):
        assert self.weight.shape[1] == N, 'an explicit kernel is tied to its number of tokens'
        return self.weight


class LowRankKernel(nn.Module):
    """Static kernel B = U V, [1, N, D]: (N + D) * rank parameters.

    `rank` coefficients per token offset weight as many channel patterns, which all offsets share.
    Both factors start like `ExplicitKernel`, so B itself starts near zero.
    """

    def __init__(self, num_tokens, d_model, rank=16):
        super().__init__()
        self.U = nn.Parameter(KERNEL_INIT_STD * torch.randn(num_tokens, rank))
        self.V = nn.Parameter(KERNEL_INIT_STD * torch.randn(rank, d_model))

    def forward(self, N):
        assert self.U.shape[0] == N, 'a low-rank kernel is tied to its number of tokens'
        return (self.U @ self.V).unsqueeze(0)


class ImplicitKernel(nn.Module):
    """Static kernel generated from the cyclic offset r / N, [1, N, D].

    As in Hyena, Fourier features of the offset pass through a small sine MLP. The features are
    periodic in N, which matches the circular closure of the variable axis. There is no decay
    window, because variables have no notion of distance. The size does not depend on N. The last
    layer is rescaled so that the kernel starts at the scale of `ExplicitKernel`.
    """

    def __init__(self, d_model, hidden=64, bands=8):
        super().__init__()
        self.register_buffer('freq', 2 * math.pi * torch.arange(1, bands + 1), persistent=False)
        self.fc1 = nn.Linear(2 * bands, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, d_model, bias=False)
        with torch.no_grad():
            rms = self(1024).pow(2).mean().sqrt()
            self.fc3.weight.mul_(KERNEL_INIT_STD / rms)

    def forward(self, N):
        weight = self.fc1.weight
        t = torch.arange(N, device=weight.device, dtype=weight.dtype) / N
        phase = t[:, None] * self.freq.to(weight.dtype)
        h = torch.cat([phase.sin(), phase.cos()], dim=-1)
        return self.fc3(torch.sin(self.fc2(torch.sin(self.fc1(h))))).unsqueeze(0)


class Fluxer(nn.Module):
    """Gated global convolution over the token axis, [B, N, D] -> [B, N, D].

        u, c, z = SiLU(W_in x)                              signal, kernel, gate
        y = u * c                                           the convolution
        output = W_out LayerNorm(dropout(y) . z)

    `closure` says what the convolution does at the ends of the axis:

        circular    N-point transforms: offsets are taken modulo N.
        causal      Transforms are zero-padded to 2N and truncated: token t reads the tokens <= t.
        symmetric   The circular convolution without its wrapped terms: token t reads the tokens
                    less than N / 2 away on either side, with the same weights as there.

    `scale` multiplies the convolution. The orthonormal transforms divide it by the square root of
    their length, N or 2N, so an ablation that changes only the closure of an axis passes the ratio
    here.

    The kernel is the sum of a dynamic part read from the input (`dynamic`) and an optional static
    part (`static`: 'none', 'explicit', 'lowrank' or 'implicit'). Either part can be switched off.

    `skip` adds a learned constant s per channel to the kernel spectrum, H = FFT(c) + s. With
    orthonormal transforms this is a delta at offset 0, so the output gains s * u: D parameters,
    whatever N, and no leak from later tokens. s starts at 1.
    """

    MAX_SUM = 64  # tokens up to which the causal convolution is written out when compiled

    def __init__(
        self,
        d_model,
        closure,
        dynamic=True,
        static='none',
        num_tokens=None,
        kernel_rank=16,
        kernel_hidden=64,
        kernel_bands=8,
        skip=False,
        dropout=0.0,
        scale=1.0,
        bias=True,
    ):
        super().__init__()
        assert closure in ('circular', 'causal', 'symmetric'), closure
        assert dynamic or static != 'none', 'the fluxer needs at least one kernel'
        self.closure, self.scale = closure, scale
        self.dynamic = dynamic
        self.proj_in = nn.Linear(d_model, (3 if dynamic else 2) * d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        self.proj_out = nn.Linear(d_model, d_model, bias=bias)
        self.skip = nn.Parameter(torch.ones(d_model)) if skip else None
        if static == 'none':
            self.static_kernel = None
        elif static == 'explicit':
            self.static_kernel = ExplicitKernel(num_tokens, d_model)
        elif static == 'lowrank':
            self.static_kernel = LowRankKernel(num_tokens, d_model, kernel_rank)
        elif static == 'implicit':
            self.static_kernel = ImplicitKernel(d_model, kernel_hidden, kernel_bands)
        else:
            raise ValueError(f'unknown static kernel: {static}')

    @staticmethod
    def causal_sum(u, c):
        """The causal convolution written out, sum_j c[j] u[i - j], [B, N, D].

        For the few tokens of the time axis torch.compile fuses it into one kernel, which is faster
        than the zero-padded FFT.
        """
        N = u.shape[1]
        y = u * c[:, :1]
        for j in range(1, N):
            y = y + F.pad(u[:, : N - j] * c[:, j : j + 1], (0, 0, j, 0))
        return y * (2 * N) ** -0.5  # the scale of the orthonormal FFTs

    def convolve(self, u, c):
        """Convolution of `u` with the kernel `c` under the closure of the layer, [B, N, D]."""
        N = u.shape[1]
        if self.closure == 'causal' and N <= self.MAX_SUM and torch.compiler.is_compiling():
            return self.causal_sum(u, c)
        n = N if self.closure == 'circular' else 2 * N
        if self.closure == 'symmetric':
            half = (N + 1) // 2  # the offsets from N / 2 on are the negative ones
            c = torch.cat([c[:, :half], c.new_zeros(c.shape[0], N, c.shape[2]), c[:, half:]], dim=1)
        uf = torch.fft.rfft(u, n=n, dim=1, norm='ortho')
        cf = torch.fft.rfft(c, n=n, dim=1, norm='ortho')
        return torch.fft.irfft(uf * cf, n=n, dim=1, norm='ortho')[:, :N]

    def forward(self, x):
        h = F.silu(self.proj_in(x))
        if self.dynamic:
            u, c, z = h.chunk(3, dim=-1)
            if self.static_kernel is not None:
                c = c + self.static_kernel(x.shape[1])
        else:
            u, z = h.chunk(2, dim=-1)
            c = self.static_kernel(x.shape[1])
        y = self.convolve(u, c)
        if self.scale != 1.0:
            y = y * self.scale
        if self.skip is not None:
            y = y + self.skip * u
        return self.proj_out(self.norm(self.dropout(y) * z))
