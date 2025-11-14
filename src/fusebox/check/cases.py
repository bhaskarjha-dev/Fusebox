"""Deterministic test case generation (>=30 calibration and ScratchLM shapes)."""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import torch

from fusebox.config import GridConfig


def _stable_seed(case_id: str) -> int:
    """Return a cross-process deterministic RNG seed independent of PYTHONHASHSEED."""
    return zlib.crc32(case_id.encode("utf-8")) & 0x7FFF_FFFF


@dataclass(frozen=True)
class SoftmaxCase:
    """Single softmax correctness/benchmark test case."""

    case_id: str
    rows: int
    cols: int
    kind: str

    def make_input(self, dtype: torch.dtype, device: torch.device | str) -> torch.Tensor:
        gen = torch.Generator(device="cpu").manual_seed(_stable_seed(self.case_id))
        if self.kind == "non_contiguous_strided":
            base = torch.randn((self.cols, self.rows * 2), generator=gen, dtype=torch.float32)
            x = base.t()[::2, :]
            return x.to(device=device, dtype=dtype)
        x = torch.randn((self.rows, self.cols), generator=gen, dtype=torch.float32)
        if self.kind == "extreme_scale":
            x = x * 1e4
        elif self.kind == "causal_all_neg_inf":
            mask = torch.triu(torch.ones((self.rows, self.cols), dtype=torch.bool), diagonal=1)
            x = x.masked_fill(mask, float("-inf"))
            # Force last row to be all -inf to validate zero-row/NaN parity
            x[-1, :] = float("-inf")
        return x.to(device=device, dtype=dtype)


@dataclass(frozen=True)
class MatmulCase:
    """Single matrix-multiplication correctness/benchmark test case."""

    case_id: str
    m: int
    n: int
    k: int
    tag: str

    def make_inputs(
        self, dtype: torch.dtype, device: torch.device | str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator(device="cpu").manual_seed(_stable_seed(self.case_id))
        scale = 1.0 / max(1.0, float(self.k) ** 0.5)
        a = (torch.randn((self.m, self.k), generator=gen, dtype=torch.float32) * scale).to(
            device=device, dtype=dtype
        )
        b = (torch.randn((self.k, self.n), generator=gen, dtype=torch.float32) * scale).to(
            device=device, dtype=dtype
        )
        return a, b


@dataclass(frozen=True)
class NormCase:
    """Single LayerNorm or RMSNorm correctness/benchmark test case."""

    case_id: str
    rows: int
    cols: int
    tag: str
    eps: float = 1e-6

    def make_inputs(
        self, dtype: torch.dtype, device: torch.device | str, *, with_bias: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        gen = torch.Generator(device="cpu").manual_seed(_stable_seed(self.case_id))
        if "non_contiguous" in self.tag or "sliced" in self.tag:
            base = torch.randn((self.rows * 2, self.cols), generator=gen, dtype=torch.float32)
            x = base[::2, :]
        else:
            x = torch.randn((self.rows, self.cols), generator=gen, dtype=torch.float32)
        if "zero" in self.tag:
            x[0, :] = 0.0
        elif "extreme" in self.tag:
            x = x * 1e3
        weight = (1.0 + 0.1 * torch.randn((self.cols,), generator=gen, dtype=torch.float32)).to(
            device=device, dtype=dtype
        )
        bias = (
            torch.randn((self.cols,), generator=gen, dtype=torch.float32).to(
                device=device, dtype=dtype
            )
            if with_bias
            else None
        )
        return x.to(device=device, dtype=dtype), weight, bias


def build_softmax_cases(grid: GridConfig) -> list[SoftmaxCase]:
    """Return S01-S10 calibration softmax cases."""
    return [
        SoftmaxCase(
            case_id=str(row["id"]),
            rows=int(row["rows"]),
            cols=int(row["cols"]),
            kind=str(row["kind"]),
        )
        for row in grid.softmax_shapes
    ]


def build_matmul_cases(grid: GridConfig) -> list[MatmulCase]:
    """Return Stage 1 standalone matmul cases."""
    return [
        MatmulCase(
            case_id=str(row["id"]),
            m=int(row["m"]),
            n=int(row["n"]),
            k=int(row["k"]),
            tag=str(row["tag"]),
        )
        for row in grid.matmul_shapes
    ]


def build_layernorm_cases(grid: GridConfig) -> list[NormCase]:
    """Return Stage 1 standalone layernorm cases."""
    return [
        NormCase(
            case_id=str(row["id"]),
            rows=int(row["rows"]),
            cols=int(row["cols"]),
            tag=str(row["tag"]),
            eps=grid.scratchlm_fixture.norm_eps,
        )
        for row in grid.layernorm_shapes
    ]


def build_scratchlm_norm_cases(grid: GridConfig) -> list[NormCase]:
    """Return >= 20 real ScratchLM tensor shapes covering decode, prefill, edge tails, and views."""
    d = grid.scratchlm_fixture.d_model
    eps = grid.scratchlm_fixture.norm_eps
    specs: list[tuple[str, int, int, str]] = [
        ("N01", 1, d, "decode_b1_t1"),
        ("N02", 4, d, "decode_b4_t1"),
        ("N03", 8, d, "decode_b8_t1"),
        ("N04", 16, d, "decode_b16_t1"),
        ("N05", 32, d, "prefill_b1_t32"),
        ("N06", 64, d, "prefill_b1_t64"),
        ("N07", 128, d, "prefill_b1_t128"),
        ("N08", 256, d, "prefill_b1_t256"),
        ("N09", 512, d, "prefill_b1_t512"),
        ("N10", 1024, d, "prefill_b1_t1024"),
        ("N11", 2048, d, "prefill_b1_t2048"),
        ("N12", 4096, d, "prefill_b2_t2048"),
        ("N13", 128, 1024, "qwen3_06b_t128"),
        ("N14", 512, 1024, "qwen3_06b_t512"),
        ("N15", 1024, 1024, "qwen3_06b_t1024"),
        ("N16", 33, 769, "odd_rows_odd_cols"),
        ("N17", 127, 1025, "odd_qwen_tail"),
        ("N18", 257, d, "non_pow2_seq_sliced"),
        ("N19", 64, d, "zero_row_guard"),
        ("N20", 64, d, "extreme_magnitude"),
        ("N21", 192, d, "non_contiguous_view"),
        ("N22", 1536, d, "prefill_b3_t512"),
        ("N23", 32768, d, "prefill_exceeds_48mb_l2"),
    ]
    return [NormCase(case_id=cid, rows=r, cols=c, tag=tag, eps=eps) for cid, r, c, tag in specs]
