"""Property-based mathematical invariants for calibration and hotspot kernels."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st

from fusebox.check.oracle import verify_dual_oracle
from fusebox.config import load_tolerances
from fusebox.models.scratchlm_fixture import rmsnorm_ref

TRITON_INTERPRET_LINUX = sys.platform.startswith("linux") and os.getenv("TRITON_INTERPRET") == "1"


@given(
    rows=st.integers(min_value=1, max_value=16),
    cols=st.integers(min_value=1, max_value=130),
    shift=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=20, deadline=None)
def test_softmax_shift_invariance_and_sum_to_one(rows: int, cols: int, shift: float) -> None:
    """Softmax preserves rank, probability simplex sum=1, and shift invariance."""
    gen = torch.Generator().manual_seed(rows * 997 + cols)
    x = torch.randn((rows, cols), generator=gen, dtype=torch.float32)
    out_orig = F.softmax(x, dim=-1)
    out_shifted = F.softmax(x + shift, dim=-1)
    torch.testing.assert_close(out_orig, out_shifted, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        out_orig.sum(dim=-1), torch.ones((rows,), dtype=torch.float32), rtol=1e-5, atol=1e-5
    )


@given(
    rows=st.integers(min_value=1, max_value=12),
    cols=st.integers(min_value=4, max_value=96),
    scale=st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=20, deadline=None)
def test_rmsnorm_positive_scale_invariance(rows: int, cols: int, scale: float) -> None:
    """RMSNorm(scale * x, w) equals RMSNorm(x, w) for positive scalar multipliers."""
    gen = torch.Generator().manual_seed(rows * 313 + cols)
    x = torch.randn((rows, cols), generator=gen, dtype=torch.float32) + 0.25
    w = torch.ones((cols,), dtype=torch.float32)
    y1 = rmsnorm_ref(x, w, eps=1e-12)
    y2 = rmsnorm_ref(x * scale, w, eps=1e-12 * (scale * scale))
    torch.testing.assert_close(y1, y2, rtol=1e-5, atol=1e-5)


@pytest.mark.triton_cpu
@pytest.mark.skipif(
    not TRITON_INTERPRET_LINUX,
    reason="Triton CPU interpreter tests run on Linux with TRITON_INTERPRET=1.",
)
@pytest.mark.parametrize("rows,cols", [(1, 1), (7, 13), (17, 129), (32, 257)])
def test_triton_cpu_interpreter_softmax_and_layernorm(rows: int, cols: int) -> None:
    """Run Triton kernels under TRITON_INTERPRET=1 against dual oracle on CPU."""
    from fusebox.kernels.stage1_microbenchmarks import layernorm_triton, softmax_triton

    tols = load_tolerances(Path("."))
    gen = torch.Generator().manual_seed(rows * 100 + cols)
    x = torch.randn((rows, cols), generator=gen, dtype=torch.float32)
    w = torch.ones((cols,), dtype=torch.float32)
    b = torch.zeros((cols,), dtype=torch.float32)

    sm_res = verify_dual_oracle(
        case_id=f"interp_sm_{rows}x{cols}",
        op_name="softmax",
        impl_name="triton_interpret",
        dtype_name="fp32",
        candidate_fn=lambda: softmax_triton(x),
        same_dtype_oracle_fn=lambda: F.softmax(x, dim=-1),
        fp64_oracle_fn=lambda: F.softmax(x.double(), dim=-1),
        tolerances=tols,
    )
    assert sm_res.passed, sm_res.error_message

    ln_res = verify_dual_oracle(
        case_id=f"interp_ln_{rows}x{cols}",
        op_name="layernorm",
        impl_name="triton_interpret",
        dtype_name="fp32",
        candidate_fn=lambda: layernorm_triton(x, w, b, eps=1e-6),
        same_dtype_oracle_fn=lambda: F.layer_norm(x, (cols,), w, b, eps=1e-6),
        fp64_oracle_fn=lambda: F.layer_norm(x.double(), (cols,), w.double(), b.double(), eps=1e-6),
        tolerances=tols,
    )
    assert ln_res.passed, ln_res.error_message
