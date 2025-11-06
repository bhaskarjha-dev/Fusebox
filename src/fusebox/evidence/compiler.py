"""Minimal git commit helper for early profiling modules."""

from __future__ import annotations

import subprocess
from pathlib import Path


def current_git_sha(repo_root: Path = Path(".")) -> str:
    """Return short HEAD SHA for provenance tagging."""
    proc = subprocess.run(
        ["git", "rev-parse", "--short=12", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() or "000000000000"
