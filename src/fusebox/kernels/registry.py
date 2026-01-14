"""Implementation registry and mandatory pre-timing correctness gate."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch

from fusebox.check.oracle import OracleCheckResult, verify_dual_oracle
from fusebox.config import ToleranceConfig

ImplKind = Literal[
    "eager", "compile", "triton", "helion", "cuda_cal", "agent_v0", "agent_post_analysis"
]


@dataclass(frozen=True)
class ImplementationSpec:
    """Registered kernel variant with capability flags."""

    name: str
    kind: ImplKind
    op_name: str
    fn: Callable[..., torch.Tensor]
    supports_cpu_interpret: bool = False
    requires_cuda: bool = True


def gate_before_timing(
    specs: list[ImplementationSpec],
    test_inputs_by_case: list[
        tuple[
            str,
            str,
            Callable[[ImplementationSpec], torch.Tensor],
            Callable[[], torch.Tensor],
            Callable[[], torch.Tensor],
        ]
    ],
    tolerances: ToleranceConfig,
) -> list[OracleCheckResult]:
    """Run dual-oracle checks across all implementations and abort if any check fails."""
    results: list[OracleCheckResult] = []
    failures: list[OracleCheckResult] = []

    for spec in specs:
        for case_id, dtype_name, make_cand, make_same, make_fp64 in test_inputs_by_case:
            res = verify_dual_oracle(
                case_id=case_id,
                op_name=spec.op_name,
                impl_name=spec.name,
                dtype_name=dtype_name,
                candidate_fn=lambda s=spec, mc=make_cand: mc(s),
                same_dtype_oracle_fn=make_same,
                fp64_oracle_fn=make_fp64,
                tolerances=tolerances,
            )
            results.append(res)
            if not res.passed:
                failures.append(res)

    if failures:
        first = failures[0]
        raise RuntimeError(
            f"Pre-timing correctness gate failed ({len(failures)}/{len(results)} failures). "
            f"First failure: {first.impl_name} on {first.case_id} ({first.dtype_name}): {first.error_message}"
        )
    return results
