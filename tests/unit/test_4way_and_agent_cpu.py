"""Tests for 4-way RMSNorm consistency, registry gating, and agent-arm regression."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

from fusebox.check.oracle import verify_dual_oracle
from fusebox.config import load_tolerances
from fusebox.kernels.hotspot_eager import rmsnorm_eager, rmsnorm_library
from fusebox.kernels.registry import ImplementationSpec, gate_before_timing
from fusebox.models.scratchlm_fixture import rmsnorm_ref

TRITON_INTERPRET_LINUX = sys.platform.startswith("linux") and os.getenv("TRITON_INTERPRET") == "1"


def test_registry_aborts_timing_on_buggy_kernel() -> None:
    """Pre-timing registry gate aborts immediately when a kernel violates dual oracle."""
    tols = load_tolerances(Path("."))
    gen = torch.Generator().manual_seed(55)
    x = torch.randn((8, 64), generator=gen, dtype=torch.float32)
    w = torch.ones((64,), dtype=torch.float32)

    bad_spec = ImplementationSpec(
        name="bad_zero",
        kind="triton",
        op_name="rmsnorm",
        fn=lambda tx, tw, eps: torch.zeros_like(tx),
        supports_cpu_interpret=True,
        requires_cuda=False,
    )
    with pytest.raises(RuntimeError, match="Pre-timing correctness gate failed"):
        gate_before_timing(
            [bad_spec],
            [
                (
                    "N_test",
                    "fp32",
                    lambda s: s.fn(x, w, 1e-6),
                    lambda: rmsnorm_ref(x, w, 1e-6),
                    lambda: rmsnorm_ref(x.double(), w.double(), 1e-6),
                )
            ],
            tols,
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_eager_and_aten_library_rmsnorm_parity(dtype: torch.dtype) -> None:
    """Eager and F.rms_norm vendor library match fp64 oracle on CPU."""
    tols = load_tolerances(Path("."))
    dname = "fp32" if dtype == torch.float32 else "bf16"
    gen = torch.Generator().manual_seed(91)
    x = torch.randn((16, 769), generator=gen, dtype=torch.float32).to(dtype)
    w = torch.ones((769,), dtype=dtype)
    for name, fn in (("eager", rmsnorm_eager), ("library", rmsnorm_library)):
        res = verify_dual_oracle(
            case_id="odd_769",
            op_name="rmsnorm",
            impl_name=name,
            dtype_name=dname,
            candidate_fn=lambda f=fn: f(x, w, 1e-6),
            same_dtype_oracle_fn=lambda: rmsnorm_ref(x, w, 1e-6),
            fp64_oracle_fn=lambda: rmsnorm_ref(x.double(), w.double(), 1e-6),
            tolerances=tols,
        )
        assert res.passed, res.error_message


@pytest.mark.triton_cpu
@pytest.mark.skipif(
    not TRITON_INTERPRET_LINUX,
    reason="Triton CPU interpreter tests run on Linux with TRITON_INTERPRET=1.",
)
def test_rmsnorm_triton_and_agent_post_analysis_cpu_interpret() -> None:
    """Run hotspot_triton (pre & post) and agent post_analysis under TRITON_INTERPRET=1."""
    from fusebox.kernels.agent_arm.post_analysis import kernel_entry as agent_post
    from fusebox.kernels.hotspot_triton import rmsnorm_triton, rmsnorm_triton_pre

    tols = load_tolerances(Path("."))
    gen = torch.Generator().manual_seed(77)
    base = torch.randn((24, 300), generator=gen, dtype=torch.float32)
    x = base[::2, :]  # non-contiguous strided view (12 x 300)
    w = torch.ones((300,), dtype=torch.float32)

    for name, fn in (
        ("triton_pre", rmsnorm_triton_pre),
        ("triton_post", rmsnorm_triton),
        ("agent_post_analysis", agent_post),
    ):
        res = verify_dual_oracle(
            case_id="strided_non_pow2_300",
            op_name="rmsnorm",
            impl_name=name,
            dtype_name="fp32",
            candidate_fn=lambda f=fn: f(x, w, 1e-6),
            same_dtype_oracle_fn=lambda: rmsnorm_ref(x, w, 1e-6),
            fp64_oracle_fn=lambda: rmsnorm_ref(x.double(), w.double(), 1e-6),
            tolerances=tols,
        )
        assert res.passed, res.error_message
