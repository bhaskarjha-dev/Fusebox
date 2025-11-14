"""Dual-oracle numerical verification (fp64 reference + same-dtype PyTorch parity)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from fusebox.config import DtypeTolerance, ToleranceConfig

DTYPE_MAP: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


@dataclass(frozen=True)
class OracleCheckResult:
    """Outcome of checking a single tensor output against fp64 and same-dtype oracles."""

    case_id: str
    op_name: str
    impl_name: str
    dtype_name: str
    passed: bool
    same_dtype_ok: bool
    fp64_bound_ok: bool
    nan_parity_ok: bool
    max_abs_err_vs_fp64: float
    torch_abs_err_vs_fp64: float
    allowed_fp64_bound: float
    max_abs_diff_same_dtype: float
    error_message: str = ""


def _tolerance_for(config: ToleranceConfig, dtype_name: str) -> DtypeTolerance:
    if dtype_name == "fp32":
        return config.fp32
    if dtype_name == "fp16":
        return config.fp16
    if dtype_name == "bf16":
        return config.bf16
    raise ValueError(f"Unsupported dtype name: {dtype_name}")


def enforce_ieee_fp32() -> None:
    """Disable TF32 silently altering fp32 matmul precision."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def verify_dual_oracle(
    *,
    case_id: str,
    op_name: str,
    impl_name: str,
    dtype_name: str,
    candidate_fn: Callable[[], torch.Tensor],
    same_dtype_oracle_fn: Callable[[], torch.Tensor],
    fp64_oracle_fn: Callable[[], torch.Tensor],
    tolerances: ToleranceConfig,
) -> OracleCheckResult:
    """Evaluate a candidate implementation against same-dtype PyTorch and fp64 oracles."""
    enforce_ieee_fp32()
    tol = _tolerance_for(tolerances, dtype_name)

    try:
        out = candidate_fn()
        ref_same = same_dtype_oracle_fn()
        ref_fp64 = fp64_oracle_fn()
    except Exception as exc:
        return OracleCheckResult(
            case_id=case_id,
            op_name=op_name,
            impl_name=impl_name,
            dtype_name=dtype_name,
            passed=False,
            same_dtype_ok=False,
            fp64_bound_ok=False,
            nan_parity_ok=False,
            max_abs_err_vs_fp64=float("inf"),
            torch_abs_err_vs_fp64=0.0,
            allowed_fp64_bound=0.0,
            max_abs_diff_same_dtype=float("inf"),
            error_message=f"Execution failed: {exc}",
        )

    if out.shape != ref_same.shape or out.dtype != ref_same.dtype:
        return OracleCheckResult(
            case_id=case_id,
            op_name=op_name,
            impl_name=impl_name,
            dtype_name=dtype_name,
            passed=False,
            same_dtype_ok=False,
            fp64_bound_ok=False,
            nan_parity_ok=False,
            max_abs_err_vs_fp64=float("inf"),
            torch_abs_err_vs_fp64=0.0,
            allowed_fp64_bound=0.0,
            max_abs_diff_same_dtype=float("inf"),
            error_message=(
                f"Shape/dtype mismatch: got {tuple(out.shape)}/{out.dtype}, "
                f"expected {tuple(ref_same.shape)}/{ref_same.dtype}"
            ),
        )

    out_nan = torch.isnan(out)
    ref_nan = torch.isnan(ref_same)
    nan_parity_ok = torch.equal(out_nan, ref_nan)

    same_dtype_ok = True
    same_err_msg = ""
    try:
        torch.testing.assert_close(out, ref_same, rtol=tol.rtol, atol=tol.atol, equal_nan=True)
    except AssertionError as exc:
        same_dtype_ok = False
        same_err_msg = str(exc)

    out_fp64 = out.detach().to(torch.float64)
    same_fp64 = ref_same.detach().to(torch.float64)
    oracle_fp64 = ref_fp64.detach().to(torch.float64)

    finite_mask = (~out_nan) & (~ref_nan) & torch.isfinite(oracle_fp64)
    if bool(finite_mask.any()):
        max_cand_err = float((out_fp64[finite_mask] - oracle_fp64[finite_mask]).abs().max().item())
        max_torch_err = float(
            (same_fp64[finite_mask] - oracle_fp64[finite_mask]).abs().max().item()
        )
        max_same_diff = float((out_fp64[finite_mask] - same_fp64[finite_mask]).abs().max().item())
        max_abs_oracle = float(oracle_fp64[finite_mask].abs().max().item())
    else:
        max_cand_err = 0.0
        max_torch_err = 0.0
        max_same_diff = 0.0
        max_abs_oracle = 0.0

    # Check Inf parity on non-finite positions
    inf_mismatch = bool(
        torch.any(
            (torch.isinf(out) != torch.isinf(ref_same))
            | (torch.isinf(out) & (torch.sign(out) != torch.sign(ref_same)))
        ).item()
    )
    if inf_mismatch:
        nan_parity_ok = False

    allowed_bound = max(
        tol.fp64_multiplier * max_torch_err, tol.abs_floor + tol.rtol * max_abs_oracle
    )
    fp64_bound_ok = max_cand_err <= allowed_bound
    passed = same_dtype_ok and fp64_bound_ok and nan_parity_ok

    msg_parts: list[str] = []
    if not nan_parity_ok:
        msg_parts.append("NaN/Inf parity mismatch against reference")
    if not same_dtype_ok:
        msg_parts.append(f"assert_close failed: {same_err_msg.splitlines()[0]}")
    if not fp64_bound_ok:
        msg_parts.append(
            f"fp64 error {max_cand_err:.3e} > bound {allowed_bound:.3e} "
            f"(2x torch err {max_torch_err:.3e})"
        )

    return OracleCheckResult(
        case_id=case_id,
        op_name=op_name,
        impl_name=impl_name,
        dtype_name=dtype_name,
        passed=passed,
        same_dtype_ok=same_dtype_ok,
        fp64_bound_ok=fp64_bound_ok,
        nan_parity_ok=nan_parity_ok,
        max_abs_err_vs_fp64=max_cand_err,
        torch_abs_err_vs_fp64=max_torch_err,
        allowed_fp64_bound=allowed_bound,
        max_abs_diff_same_dtype=max_same_diff,
        error_message="; ".join(msg_parts),
    )
