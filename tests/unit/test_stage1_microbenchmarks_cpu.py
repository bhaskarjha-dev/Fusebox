"""CPU tests for ScratchLM fixture shapes, matmul IEEE interpret parity, and CLI smoke."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

from fusebox.check.oracle import verify_dual_oracle
from fusebox.config import load_grid, load_tolerances
from fusebox.demo import run_offline_demo
from fusebox.models.scratchlm_fixture import ScratchLMFixture, rmsnorm_ref

TRITON_INTERPRET_LINUX = sys.platform.startswith("linux") and os.getenv("TRITON_INTERPRET") == "1"


def test_scratchlm_fixture_prefill_and_decode_shapes() -> None:
    """ScratchLM fixture executes prefill + KV-cached decode steps deterministically."""
    grid = load_grid(Path("."))
    model = ScratchLMFixture(grid.scratchlm_fixture, norm_fn=rmsnorm_ref).eval()
    prompt = torch.randint(0, grid.scratchlm_fixture.vocab_size, (1, 16))
    logits, caches = model(prompt)
    assert logits.shape == (1, 16, grid.scratchlm_fixture.vocab_size)
    assert len(caches) == grid.scratchlm_fixture.n_layers

    next_tok = logits[:, -1:, :].argmax(dim=-1)
    step_logits, step_caches = model(next_tok, kv_caches=caches, offset=16)
    assert step_logits.shape == (1, 1, grid.scratchlm_fixture.vocab_size)
    assert step_caches[0][0].shape[2] == 17


@pytest.mark.triton_cpu
@pytest.mark.skipif(
    not TRITON_INTERPRET_LINUX,
    reason="Triton CPU interpreter tests run on Linux with TRITON_INTERPRET=1.",
)
def test_triton_matmul_ieee_fp32_interpret() -> None:
    """Verify Triton matmul uses IEEE fp32 precision on CPU interpreter."""
    from fusebox.kernels.stage1_microbenchmarks import matmul_triton

    tols = load_tolerances(Path("."))
    gen = torch.Generator().manual_seed(123)
    a = torch.randn((33, 45), generator=gen, dtype=torch.float32) * 0.1
    b = torch.randn((45, 37), generator=gen, dtype=torch.float32) * 0.1

    res = verify_dual_oracle(
        case_id="interp_mm_33x37x45",
        op_name="matmul",
        impl_name="triton_interpret",
        dtype_name="fp32",
        candidate_fn=lambda: matmul_triton(a, b),
        same_dtype_oracle_fn=lambda: torch.mm(a, b),
        fp64_oracle_fn=lambda: torch.mm(a.double(), b.double()),
        tolerances=tols,
    )
    assert res.passed, res.error_message


def test_offline_demo_generates_png_and_summary() -> None:
    """Verify offline demo executes cleanly and produces <200 KB roofline figure."""
    summary = run_offline_demo(Path("."))
    assert summary["checks_passed"] == summary["checks_total"]
    assert summary["ncu_fixture_pre_ok"]
    assert summary["ncu_fixture_post_ok"]
    fig = Path(summary["demo_figure"])
    assert fig.exists()
    assert fig.stat().st_size <= 200 * 1024
