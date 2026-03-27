# Fusebox

Profile-guided GPU kernel analysis comparing eager PyTorch, `torch.compile`, Triton, and Helion on `NVIDIA RTX 3500 Ada Generation Laptop GPU` (`12 GB`, `SM 8.9`), paired with local CUDA C++ calibration and Nsight Compute (`ncu`) roofline analysis.

## Quick Start

```bash
make setup
make check
make test
make demo
```

## Documentation

- [docs/architecture.md](docs/architecture.md)
- [docs/PROCESS.md](docs/PROCESS.md)
