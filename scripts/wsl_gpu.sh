#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:/usr/local/cuda-13.0/bin:/opt/nvidia/nsight-compute/2025.3.1:$PATH"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${FUSEBOX_WSL_VENV:-$HOME/.venvs/fusebox}"

cd "$REPO_DIR"
export UV_PROJECT_ENVIRONMENT="$VENV_DIR"

if [[ "${1:-}" == "setup" ]]; then
  uv python install 3.14
  uv sync --locked --python 3.14
  exit 0
fi

if [[ $# -eq 0 ]]; then
  echo "Usage: bash scripts/wsl_gpu.sh <setup|cmd ...>"
  exit 1
fi

exec uv run --no-sync "$@"
