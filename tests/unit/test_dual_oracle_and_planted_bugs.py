"""Dual-oracle verification tests and three mandatory planted-bug failure gates."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from fusebox.check.oracle import verify_dual_oracle
from fusebox.config import load_tolerances


def _buggy_softmax_no_max_sub(x: torch.Tensor) -> torch.Tensor:
    """Planted bug #1: omits row-max subtraction, causing exp overflow on scaled inputs."""
    ex = torch.exp(x.float())
    return (ex / ex.sum(dim=-1, keepdim=True)).to(x.dtype)


def _buggy_rmsnorm_bf16_accum(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Planted bug #2: reduces squared sum in bf16 (swamping small terms once acc >= 256)."""
    sq = (x * x).to(torch.bfloat16)
    acc = torch.zeros((x.shape[0], 1), dtype=torch.bfloat16, device=x.device)
    for col in range(x.shape[1]):
        acc = (acc + sq[:, col : col + 1]).to(torch.bfloat16)
    mean_sq = (acc / float(x.shape[1])).to(torch.bfloat16)
    inv_rms = torch.rsqrt((mean_sq + eps).float()).to(torch.bfloat16)
    return (x * inv_rms) * weight


def _buggy_odd_tail_off_by_one(x: torch.Tensor) -> torch.Tensor:
    """Planted bug #3: off-by-one tail mask drops the final column of odd-width rows."""
    out = F.softmax(x.float(), dim=-1).to(x.dtype)
    if x.shape[-1] % 2 == 1:
        out[..., -1] = 0.0
    return out


def test_planted_bug_1_softmax_overflow_caught() -> None:
    """Gate 1: softmax without max subtraction fails on x * 100."""
    tols = load_tolerances(Path("."))
    gen = torch.Generator().manual_seed(7)
    x = torch.randn((32, 128), generator=gen, dtype=torch.float32) * 100.0
    res = verify_dual_oracle(
        case_id="planted_bug_softmax_overflow",
        op_name="softmax",
        impl_name="buggy_no_max",
        dtype_name="fp32",
        candidate_fn=lambda: _buggy_softmax_no_max_sub(x),
        same_dtype_oracle_fn=lambda: F.softmax(x, dim=-1),
        fp64_oracle_fn=lambda: F.softmax(x.double(), dim=-1),
        tolerances=tols,
    )
    assert not res.passed
    assert not res.nan_parity_ok or not res.same_dtype_ok


def test_planted_bug_2_bf16_accumulator_breaks_fp64_bound() -> None:
    """Gate 2: keeping RMSNorm accumulator in bf16 breaks dual-oracle fp64 bound."""
    tols = load_tolerances(Path("."))
    gen = torch.Generator().manual_seed(11)
    # 768 elements of magnitude ~1.0 exceed bf16 7-bit mantissa precision (ulp=2.0 at 256)
    x = torch.randn((32, 768), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    w = torch.ones((768,), dtype=torch.bfloat16)

    def ref_same() -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(
            torch.bfloat16
        ) * w

    def ref_fp64() -> torch.Tensor:
        xd = x.double()
        return (xd * torch.rsqrt(xd.pow(2).mean(dim=-1, keepdim=True) + 1e-6)) * w.double()

    res = verify_dual_oracle(
        case_id="planted_bug_bf16_accum",
        op_name="rmsnorm",
        impl_name="buggy_bf16_accum",
        dtype_name="bf16",
        candidate_fn=lambda: _buggy_rmsnorm_bf16_accum(x, w),
        same_dtype_oracle_fn=ref_same,
        fp64_oracle_fn=ref_fp64,
        tolerances=tols,
    )
    assert not res.passed


def test_planted_bug_3_odd_width_tail_mask_caught() -> None:
    """Gate 3: off-by-one odd-width mask triggers failure cleanly."""
    tols = load_tolerances(Path("."))
    gen = torch.Generator().manual_seed(19)
    x = torch.randn((16, 257), generator=gen, dtype=torch.float32)
    res = verify_dual_oracle(
        case_id="planted_bug_odd_tail",
        op_name="softmax",
        impl_name="buggy_tail",
        dtype_name="fp32",
        candidate_fn=lambda: _buggy_odd_tail_off_by_one(x),
        same_dtype_oracle_fn=lambda: F.softmax(x, dim=-1),
        fp64_oracle_fn=lambda: F.softmax(x.double(), dim=-1),
        tolerances=tols,
    )
    assert not res.passed


@pytest.mark.parametrize(
    "dtype_name,dtype", [("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)]
)
def test_dual_oracle_passes_reference_softmax(dtype_name: str, dtype: torch.dtype) -> None:
    """Reference PyTorch softmax passes dual oracle across fp32, fp16, and bf16."""
    tols = load_tolerances(Path("."))
    gen = torch.Generator().manual_seed(42)
    x = torch.randn((32, 257), generator=gen, dtype=torch.float32).to(dtype)
    res = verify_dual_oracle(
        case_id=f"ref_softmax_{dtype_name}",
        op_name="softmax",
        impl_name="torch_ref",
        dtype_name=dtype_name,
        candidate_fn=lambda: F.softmax(x.float(), dim=-1).to(dtype),
        same_dtype_oracle_fn=lambda: F.softmax(x.float(), dim=-1).to(dtype),
        fp64_oracle_fn=lambda: F.softmax(x.double(), dim=-1),
        tolerances=tols,
    )
    assert res.passed
