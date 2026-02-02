"""PyTorch Profiler hotspot analyzer on the ScratchLM model fixture."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch.profiler import ProfilerActivity, profile

from fusebox.config import load_grid
from fusebox.evidence.compiler import current_git_sha
from fusebox.models.scratchlm_fixture import ScratchLMFixture, external_scratchlm_repo


def run_hotspot_profile(
    *,
    repo_root: Path = Path("."),
    batch_size: int = 4,
    prefill_len: int = 512,
    decode_steps: int = 32,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Profile ScratchLM prefill + decode using record_function scopes (no double-counting)."""
    t0 = time.perf_counter()
    grid = load_grid(repo_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and dtype == torch.float16:
        dtype = torch.float32

    model = ScratchLMFixture(grid.scratchlm_fixture).to(device=device, dtype=dtype).eval()
    prompt = torch.randint(
        0, grid.scratchlm_fixture.vocab_size, (batch_size, prefill_len), device=device
    )

    with torch.inference_mode():
        # Warmup
        for _ in range(3):
            logits, caches = model(prompt)
            next_tok = logits[:, -1:, :].argmax(dim=-1)
            for s in range(decode_steps):
                logits, caches = model(next_tok, kv_caches=caches, offset=prefill_len + s)
                next_tok = logits.argmax(dim=-1)
        if device.type == "cuda":
            torch.cuda.synchronize()

        activities = [ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)

        with profile(activities=activities, record_shapes=True) as prof:
            logits, caches = model(prompt)
            next_tok = logits[:, -1:, :].argmax(dim=-1)
            for s in range(decode_steps):
                logits, caches = model(next_tok, kv_caches=caches, offset=prefill_len + s)
                next_tok = logits.argmax(dim=-1)
            if device.type == "cuda":
                torch.cuda.synchronize()

    bucket_cuda_us: dict[str, float] = {}
    bucket_cpu_us: dict[str, float] = {}
    bucket_calls: dict[str, int] = {}
    for evt in prof.key_averages():
        if not evt.key.startswith("fusebox."):
            continue
        op = evt.key.split(".", 1)[1]
        if evt.device_type == torch.autograd.DeviceType.CUDA:
            cuda_us = float(
                getattr(evt, "device_time_total", 0.0)
                or getattr(evt, "cuda_time_total", 0.0)
                or 0.0
            )
            bucket_cuda_us[op] = bucket_cuda_us.get(op, 0.0) + cuda_us
        elif evt.device_type == torch.autograd.DeviceType.CPU:
            cpu_us = float(getattr(evt, "cpu_time_total", 0.0) or 0.0)
            bucket_cpu_us[op] = bucket_cpu_us.get(op, 0.0) + cpu_us
            bucket_calls[op] = bucket_calls.get(op, 0) + int(evt.count)
            # Fallback if CPU-only run with zero CUDA events
            if device.type == "cpu":
                bucket_cuda_us.setdefault(op, 0.0)

    # Use CUDA device time when GPU is present, else CPU wall time
    all_ops = sorted(set(bucket_cuda_us) | set(bucket_cpu_us))
    primary_us = {
        op: (
            bucket_cuda_us.get(op, 0.0)
            if device.type == "cuda" and sum(bucket_cuda_us.values()) > 0
            else bucket_cpu_us.get(op, 0.0)
        )
        for op in all_ops
    }
    total_primary_us = max(1e-9, sum(primary_us.values()))
    total_cpu_us = max(1e-9, sum(bucket_cpu_us.values()))

    ranked = sorted(
        (
            {
                "operator": op,
                "cuda_time_ms": round(bucket_cuda_us.get(op, 0.0) / 1000.0, 4),
                "cpu_wall_ms": round(bucket_cpu_us.get(op, 0.0) / 1000.0, 4),
                "calls": bucket_calls.get(op, 0),
                "share_pct": round(100.0 * primary_us[op] / total_primary_us, 2),
                "cpu_share_pct": round(100.0 * bucket_cpu_us.get(op, 0.0) / total_cpu_us, 2),
            }
            for op in primary_us
        ),
        key=lambda r: r["cuda_time_ms"] if device.type == "cuda" else r["cpu_wall_ms"],
        reverse=True,
    )

    non_gemm = [
        r
        for r in ranked
        if r["operator"] not in {"linear_gemm", "embedding", "residual_add", "kv_cache_update"}
    ]
    top_non_gemm = non_gemm[0] if non_gemm else ranked[0]
    locked_match = next((r for r in ranked if r["operator"] == grid.hotspot_operator), top_non_gemm)
    selected = locked_match if grid.hotspot_locked else top_non_gemm

    sha = current_git_sha(repo_root)
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    out_dir = repo_root / "results" / "hotspot" / f"{today}-{sha}"
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "date": today,
        "commit_sha": sha,
        "hardware": gpu_name,
        "device_type": device.type,
        "dtype": str(dtype).replace("torch.", ""),
        "model_fixture": grid.scratchlm_fixture.model_dump(),
        "external_scratchlm_repo": external_scratchlm_repo(),
        "workload": {
            "batch_size": batch_size,
            "prefill_len": prefill_len,
            "decode_steps": decode_steps,
        },
        "profile_steps": 1 + decode_steps,
        "total_profiled_ms": round(total_primary_us / 1000.0, 4),
        "operator_breakdown": ranked,
        "top_ranked_operator": top_non_gemm,
        "selection_locked": grid.hotspot_locked,
        "selected_hotspot": selected,
        "calibration_kernel": "softmax",
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "profile.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
