# Fusebox

Profile-guided GPU kernel analysis comparing eager PyTorch, `torch.compile`, hand-written Triton, and autotuned Helion on `NVIDIA RTX 3500 Ada 12 GB` (SM 8.9) with local Nsight Compute (`ncu`) roofline analysis.

## Commands

- `make setup`: install `uv.lock` dependencies (`Python 3.14`)
- `make check`: run `ruff`, `pyrefly`, `uv lock --check`, repository hygiene checks, and `evidence.json` reproducibility check
- `make test`: run unit, property, dual-oracle, planted-bug, and schema contract tests (`TRITON_INTERPRET=1` on Linux)
- `make demo`: run offline CPU verification and regenerate demo figures/tables
- `make hot-spot`: profile the standalone LM fixture on `RTX 3500 Ada 12 GB` and record operator selection
- `make eval`: run pre-timing dual-oracle checks across all kernel variants, then benchmark against `torch.compile` and vendor libraries plus end-to-end LM throughput
- `make profile`: run local `ncu` hardware counter capture before and after the targeted optimization change
- `make roofline`: generate log-log roofline figures (`< 200 KB`) and analytical byte/FLOP tables
- `make evidence`: deterministically compile `evidence.json` and update the `README.md` evidence table

## Engineering Rules

- Package layout uses `src/fusebox/` with `uv_build`, `ruff`, `pyrefly`, `pytest`, and `hypothesis`.
- Correctness across `fp32` (IEEE, `allow_tf32=False`), `fp16`, and `bf16` gates all latency runs.
- Headline speed ratios always compare against `torch.compile` and vendor library calls (`ATen`/`cuBLAS`), reporting slowdowns beside speedups.
- Keep `.venv/`, `.ncu-rep`, `.cubin`, `.ptx`, `.so`, `.pyd`, and model weights out of git; all tracked files must stay `<= 200 KB`.
