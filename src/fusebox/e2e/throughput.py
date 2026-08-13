"""End-to-end ScratchLM tok/s throughput measurement with Amdahl reconciliation."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from fusebox.bench.stats import percentile_bootstrap_ci
from fusebox.config import load_grid
from fusebox.evidence.compiler import current_git_sha
from fusebox.models.scratchlm_fixture import ScratchLMFixture, rmsnorm_ref


def amdahls_law_speedup(hotspot_fraction: float, kernel_speedup: float) -> float:
    """Predict theoretical end-to-end speedup from operator time fraction f and speedup s."""
    f = min(max(hotspot_fraction, 0.0), 1.0)
    s = max(kernel_speedup, 1e-6)
    return 1.0 / ((1.0 - f) + (f / s))


def measure_lm_throughput(
    *,
    repo_root: Path = Path("."),
    tuned_norm_fn: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor] | None = None,
    hotspot_fraction: float = 0.0,
    micro_speedup: float = 1.0,
    batch_size: int = 4,
    prefill_len: int = 512,
    decode_tokens: int = 64,
    repeats: int = 12,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Measure prefill and autoregressive decode tok/s with baseline vs fused kernel."""
    grid = load_grid(repo_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and dtype == torch.float16:
        dtype = torch.float32

    torch.manual_seed(1234)
    model = (
        ScratchLMFixture(grid.scratchlm_fixture, norm_fn=rmsnorm_ref)
        .to(device=device, dtype=dtype)
        .eval()
    )
    prompt = torch.randint(
        0, grid.scratchlm_fixture.vocab_size, (batch_size, prefill_len), device=device
    )

    def _run_once(
        norm_callable: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor],
    ) -> tuple[float, float]:
        model.set_norm_fn(norm_callable)
        with torch.inference_mode():
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_prefill_start = time.perf_counter()
            logits, caches = model(prompt)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_prefill_end = time.perf_counter()

            next_tok = logits[:, -1:, :].argmax(dim=-1)
            t_dec_start = time.perf_counter()
            for s in range(decode_tokens):
                logits, caches = model(next_tok, kv_caches=caches, offset=prefill_len + s)
                next_tok = logits.argmax(dim=-1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_dec_end = time.perf_counter()

        prefill_tps = (batch_size * prefill_len) / max(1e-9, t_prefill_end - t_prefill_start)
        decode_tps = (batch_size * decode_tokens) / max(1e-9, t_dec_end - t_dec_start)
        return prefill_tps, decode_tps

    # Warmup both arms before interleaved measurements
    for _ in range(3):
        _run_once(rmsnorm_ref)
        if tuned_norm_fn is not None:
            _run_once(tuned_norm_fn)

    base_prefill: list[float] = []
    base_decode: list[float] = []
    tuned_prefill: list[float] = []
    tuned_decode: list[float] = []
    active_tuned = tuned_norm_fn or rmsnorm_ref

    for r in range(repeats):
        if r % 2 == 0:
            bp, bd = _run_once(rmsnorm_ref)
            tp, td = _run_once(active_tuned)
        else:
            tp, td = _run_once(active_tuned)
            bp, bd = _run_once(rmsnorm_ref)
        base_prefill.append(bp)
        base_decode.append(bd)
        tuned_prefill.append(tp)
        tuned_decode.append(td)

    base_dec_med = float(np.median(base_decode))
    tuned_dec_med = float(np.median(tuned_decode))
    base_pre_med = float(np.median(base_prefill))
    tuned_pre_med = float(np.median(tuned_prefill))

    decode_deltas = [t - b for t, b in zip(tuned_decode, base_decode, strict=True)]
    delta_ci_lo, delta_ci_hi = percentile_bootstrap_ci(decode_deltas)
    base_dec_ci = percentile_bootstrap_ci(base_decode)
    tuned_dec_ci = percentile_bootstrap_ci(tuned_decode)

    observed_ratio = tuned_dec_med / max(1e-9, base_dec_med)
    amdahl_pred = amdahls_law_speedup(hotspot_fraction, micro_speedup)

    sha = current_git_sha(repo_root)
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    headline_summary = (
        f"decode {base_dec_med:.1f} -> {tuned_dec_med:.1f} tok/s "
        f"({observed_ratio:.3f}x; Amdahl pred {amdahl_pred:.3f}x)"
    ).replace(" -> ", " to ")

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "suite": "scratchlm_e2e",
        "suite_kind": "offline",
        "dataset_version": "1.0.0",
        "dataset_sha256": "0" * 64,
        "commit_sha": sha,
        "timestamp": datetime.now(UTC).isoformat(),
        "inspect_version": "n/a-kernel-suite",
        "holdout_version": "standalone-1.0.0",
        "environment": {"gpu_name": gpu_name, "device_type": device.type},
        "metrics": [
            {
                "name": "decode_tok_s_baseline",
                "role": "invariant",
                "value": round(base_dec_med, 3),
                "ci_low": round(base_dec_ci[0], 3),
                "ci_high": round(base_dec_ci[1], 3),
                "ci_method": "percentile_bootstrap",
                "resamples": 10000,
                "n": repeats,
            },
            {
                "name": "decode_tok_s_tuned",
                "role": "gated",
                "value": round(tuned_dec_med, 3),
                "ci_low": round(tuned_dec_ci[0], 3),
                "ci_high": round(tuned_dec_ci[1], 3),
                "ci_method": "percentile_bootstrap",
                "resamples": 10000,
                "n": repeats,
            },
        ],
        "run_config": {
            "mode": device.type,
            "repeats": repeats,
            "batch_size": batch_size,
            "prefill_len": prefill_len,
            "decode_tokens": decode_tokens,
            "baseline_prefill_tok_s": round(base_pre_med, 2),
            "tuned_prefill_tok_s": round(tuned_pre_med, 2),
            "baseline_decode_tok_s": round(base_dec_med, 2),
            "tuned_decode_tok_s": round(tuned_dec_med, 2),
            "decode_delta_tok_s": round(tuned_dec_med - base_dec_med, 2),
            "delta_ci_low": round(delta_ci_lo, 2),
            "delta_ci_high": round(delta_ci_hi, 2),
            "observed_decode_speedup": round(observed_ratio, 4),
            "hotspot_time_fraction": round(hotspot_fraction, 4),
            "microbenchmark_speedup": round(micro_speedup, 4),
            "amdahl_predicted_speedup": round(amdahl_pred, 4),
            "headline_summary": headline_summary,
        },
    }
    out_dir = repo_root / "results" / "e2e" / f"{today}-{sha}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
