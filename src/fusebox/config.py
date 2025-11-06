"""Configuration loading and deterministic config hashing for Fusebox."""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class DtypeTolerance(BaseModel):
    """Numerical tolerance policy for a single floating-point dtype."""

    rtol: float
    atol: float
    fp64_multiplier: float = 2.0
    abs_floor: float


class ToleranceConfig(BaseModel):
    """Versioned tolerance matrix loaded from config/tolerances.toml."""

    schema_version: str
    fp32: DtypeTolerance
    fp16: DtypeTolerance
    bf16: DtypeTolerance


class GpuSpec(BaseModel):
    """Target GPU identity and architectural metadata."""

    name: str
    architecture: str
    compute_capability: str
    vram_gb: int
    l2_cache_mb: float
    sm_count: int


class RooflineCeilings(BaseModel):
    """Theoretical and empirical bandwidth/compute ceilings."""

    dram_bw_gb_s: float
    fp32_tflops: float = 0.0
    fp16_tensor_tflops: float = 0.0
    bf16_tensor_tflops: float = 0.0


class EmpiricalCeilings(BaseModel):
    """Empirically measured ceilings on the target GPU."""

    status: str
    dram_bw_gb_s: float
    fp32_ieee_tflops: float
    tf32_tflops: float
    fp16_tflops: float
    bf16_tflops: float
    measured_at: str = ""


class CeilingsConfig(BaseModel):
    """Versioned GPU hardware and empirical ceiling configuration."""

    schema_version: str
    as_of_date: str
    gpu: GpuSpec
    datasheet: RooflineCeilings
    empirical: EmpiricalCeilings


class ScratchLMArch(BaseModel):
    """Standalone language model architectural parameters."""

    name: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    mlp_dim: int
    vocab_size: int
    max_seq_len: int
    norm_eps: float


class GridConfig(BaseModel):
    """Frozen test and benchmark shape grids."""

    schema_version: str
    matmul_shapes: list[dict[str, Any]]
    softmax_shapes: list[dict[str, Any]]
    layernorm_shapes: list[dict[str, Any]]
    scratchlm_fixture: ScratchLMArch
    hotspot_locked: bool = False
    hotspot_operator: str = "pending"
    hotspot_shapes: list[dict[str, Any]] = Field(default_factory=list)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_tolerances(repo_root: Path = Path(".")) -> ToleranceConfig:
    """Load config/tolerances.toml."""
    raw = tomllib.loads((repo_root / "config" / "tolerances.toml").read_text(encoding="utf-8"))
    tols = raw["tolerances"]
    return ToleranceConfig(
        schema_version=raw["schema_version"],
        fp32=DtypeTolerance(**tols["fp32"]),
        fp16=DtypeTolerance(**tols["fp16"]),
        bf16=DtypeTolerance(**tols["bf16"]),
    )


def load_ceilings(repo_root: Path = Path(".")) -> CeilingsConfig:
    """Load config/ceilings.toml."""
    raw = tomllib.loads((repo_root / "config" / "ceilings.toml").read_text(encoding="utf-8"))
    return CeilingsConfig(
        schema_version=raw["schema_version"],
        as_of_date=raw["as_of_date"],
        gpu=GpuSpec(**raw["gpu"]),
        datasheet=RooflineCeilings(**raw["datasheet"]),
        empirical=EmpiricalCeilings(**raw["empirical"]),
    )


def load_grid(repo_root: Path = Path(".")) -> GridConfig:
    """Load config/grid.toml."""
    raw = tomllib.loads((repo_root / "config" / "grid.toml").read_text(encoding="utf-8"))
    s1 = raw["stage1_microbenchmarks"]
    hs = raw.get("hotspot", {})
    return GridConfig(
        schema_version=raw["schema_version"],
        matmul_shapes=s1["matmul_shapes"],
        softmax_shapes=s1["softmax_shapes"],
        layernorm_shapes=s1["layernorm_shapes"],
        scratchlm_fixture=ScratchLMArch(**raw["scratchlm_fixture"]),
        hotspot_locked=bool(hs.get("locked", False)),
        hotspot_operator=str(hs.get("operator", "pending")),
        hotspot_shapes=list(hs.get("shapes", [])),
    )


def load_prices(repo_root: Path = Path(".")) -> dict[str, Any]:
    """Load config/prices.yaml."""
    return dict(yaml.safe_load((repo_root / "config" / "prices.yaml").read_text(encoding="utf-8")))


def config_fingerprint(repo_root: Path = Path(".")) -> dict[str, str]:
    """Return version and SHA-256 digests of all frozen config files."""
    files = {
        "tolerances": repo_root / "config" / "tolerances.toml",
        "grid": repo_root / "config" / "grid.toml",
        "ceilings": repo_root / "config" / "ceilings.toml",
        "prices": repo_root / "config" / "prices.yaml",
    }
    digest_blob = json.dumps(
        {name: sha256_file(p) for name, p in sorted(files.items())}, sort_keys=True
    )
    return {
        **{f"{name}_sha256": sha256_file(p) for name, p in files.items()},
        "bundle_sha256": hashlib.sha256(digest_blob.encode("utf-8")).hexdigest(),
    }
