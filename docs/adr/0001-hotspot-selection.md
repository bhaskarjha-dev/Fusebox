# ADR 0001: Profile-First Hotspot Kernel Selection

- **Status:** Proposed
- **Date:** 2026-02-02
- **Hardware Target:** `NVIDIA RTX 3500 Ada Generation Laptop GPU` (`12 GB`, `SM 8.9`)

## Context

Prior to implementing four-way optimization and Nsight Compute roofline captures, Fusebox requires an empirically profiled non-cuBLAS operator from the standalone `ScratchLM` architecture fixture (`nanochat 12L` / `Qwen3-0.6B` shapes), while keeping row-wise `softmax` separate as the calibration baseline.

## Plan

1. Collect CUDA self-time operator rankings via `make hot-spot`.
2. Lock the selected hotspot operator and tensor grid in `config/grid.toml`.
