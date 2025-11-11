"""Standalone ScratchLM model fixture (nanochat 12L and Qwen3-0.6B profiles) with optional external hook."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import record_function

from fusebox.config import ScratchLMArch


@dataclass(frozen=True)
class ModelStepInputs:
    """Deterministic forward/decode inputs for profiling and throughput runs."""

    input_ids: torch.Tensor
    kv_cache_len: int = 0


def rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Reference RMSNorm computed in fp32 accumulation and cast back to input dtype."""
    x_fp32 = x.float()
    inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_fp32 * inv_rms).to(x.dtype) * weight


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, theta: float = 10000.0, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine rotary embedding tables."""
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    pos = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, offset: int = 0
) -> torch.Tensor:
    """Apply rotary embeddings to [B, H, T, D] tensors."""
    seq_len = x.shape[2]
    c = cos[offset : offset + seq_len].unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin[offset : offset + seq_len].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)
    return rotated


class CausalSelfAttention(nn.Module):
    """Multi-head / grouped-query causal attention with explicit projection and SDPA."""

    def __init__(self, arch: ScratchLMArch) -> None:
        super().__init__()
        self.n_heads = arch.n_heads
        self.n_kv_heads = arch.n_kv_heads
        self.head_dim = arch.head_dim
        self.q_proj = nn.Linear(arch.d_model, arch.n_heads * arch.head_dim, bias=False)
        self.k_proj = nn.Linear(arch.d_model, arch.n_kv_heads * arch.head_dim, bias=False)
        self.v_proj = nn.Linear(arch.d_model, arch.n_kv_heads * arch.head_dim, bias=False)
        self.o_proj = nn.Linear(arch.n_heads * arch.head_dim, arch.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        with record_function("fusebox.linear_gemm"):
            q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        with record_function("fusebox.rope"):
            q = apply_rope(q, cos, sin, offset=offset)
            k = apply_rope(k, cos, sin, offset=offset)

        with record_function("fusebox.kv_cache_update"):
            if kv_cache is not None:
                k_prev, v_prev = kv_cache
                k = torch.cat((k_prev, k), dim=2)
                v = torch.cat((v_prev, v), dim=2)
            new_cache = (k, v)

        with record_function("fusebox.attention_sdpa"):
            if self.n_kv_heads != self.n_heads:
                repeat = self.n_heads // self.n_kv_heads
                k_attn = k.repeat_interleave(repeat, dim=1)
                v_attn = v.repeat_interleave(repeat, dim=1)
            else:
                k_attn, v_attn = k, v

            is_causal = seq_len > 1 and kv_cache is None
            attn_out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=is_causal)
            merged = (
                attn_out.transpose(1, 2)
                .contiguous()
                .view(bsz, seq_len, self.n_heads * self.head_dim)
            )
        with record_function("fusebox.linear_gemm"):
            out = self.o_proj(merged)
        return out, new_cache


class TransformerBlock(nn.Module):
    """Pre-norm decoder block with swappable RMSNorm kernel."""

    def __init__(
        self,
        arch: ScratchLMArch,
        norm_fn: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.eps = arch.norm_eps
        self.norm_fn = norm_fn or rmsnorm_ref
        self.attn_norm_weight = nn.Parameter(torch.ones(arch.d_model))
        self.mlp_norm_weight = nn.Parameter(torch.ones(arch.d_model))
        self.attn = CausalSelfAttention(arch)
        self.gate_proj = nn.Linear(arch.d_model, arch.mlp_dim, bias=False)
        self.up_proj = nn.Linear(arch.d_model, arch.mlp_dim, bias=False)
        self.down_proj = nn.Linear(arch.mlp_dim, arch.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        with record_function("fusebox.rmsnorm"):
            normed_attn = self.norm_fn(x, self.attn_norm_weight, self.eps)
        attn_out, new_cache = self.attn(normed_attn, cos, sin, kv_cache=kv_cache, offset=offset)
        with record_function("fusebox.residual_add"):
            h = x + attn_out
        with record_function("fusebox.rmsnorm"):
            normed_mlp = self.norm_fn(h, self.mlp_norm_weight, self.eps)
        with record_function("fusebox.linear_gemm"):
            gate_val = self.gate_proj(normed_mlp)
            up_val = self.up_proj(normed_mlp)
        with record_function("fusebox.mlp_swiglu"):
            gated = F.silu(gate_val) * up_val
        with record_function("fusebox.linear_gemm"):
            mlp_out = self.down_proj(gated)
        with record_function("fusebox.residual_add"):
            out = h + mlp_out
        return out, new_cache


class ScratchLMFixture(nn.Module):
    """Standalone small transformer matching ScratchLM nanochat-12L / Qwen3-0.6B shapes."""

    def __init__(
        self,
        arch: ScratchLMArch,
        norm_fn: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.norm_fn = norm_fn or rmsnorm_ref
        self.tok_emb = nn.Embedding(arch.vocab_size, arch.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(arch, norm_fn=self.norm_fn) for _ in range(arch.n_layers)]
        )
        self.final_norm_weight = nn.Parameter(torch.ones(arch.d_model))
        self.lm_head = nn.Linear(arch.d_model, arch.vocab_size, bias=False)
        cos, sin = precompute_rope_freqs(arch.head_dim, arch.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def set_norm_fn(
        self, norm_fn: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]
    ) -> None:
        """Swap RMSNorm implementation across all blocks and final norm."""
        self.norm_fn = norm_fn
        for blk in self.blocks:
            if isinstance(blk, TransformerBlock):
                blk.norm_fn = norm_fn

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        offset: int = 0,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        with record_function("fusebox.embedding"):
            x = self.tok_emb(input_ids)
        cos = self.rope_cos
        sin = self.rope_sin
        assert isinstance(cos, torch.Tensor) and isinstance(sin, torch.Tensor)
        next_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, blk in enumerate(self.blocks):
            layer_cache = kv_caches[idx] if kv_caches is not None else None
            x, new_cache = blk(x, cos, sin, kv_cache=layer_cache, offset=offset)
            next_caches.append(new_cache)
        with record_function("fusebox.rmsnorm"):
            x = self.norm_fn(x, self.final_norm_weight, self.arch.norm_eps)
        with record_function("fusebox.linear_gemm"):
            logits = self.lm_head(x)
        return logits, next_caches


def external_scratchlm_repo() -> str | None:
    """Return optional SCRATCHLM_REPO path when configured."""
    val = os.getenv("SCRATCHLM_REPO", "").strip()
    return val or None
