"""Repository hygiene, privacy exclusion, and file-size verification for Fusebox."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

FORBIDDEN_STRINGS = [
    "modal",
    "kramak",
    "litellm",
    "langfuse",
    "my-career",
]

FORBIDDEN_FILES = [
    "CONTRACT.md",
    "CLAUDE.md",
    "GEMINI.md",
]

FORBIDDEN_BINARY_SUFFIXES = {
    ".ncu-rep",
    ".nsys-rep",
    ".cubin",
    ".ptx",
    ".fatbin",
    ".so",
    ".pyd",
    ".dll",
    ".safetensors",
    ".pt",
    ".pth",
}

MAX_FILE_BYTES = 200 * 1024
MAX_REPO_BYTES = 2 * 1024 * 1024
TEXT_EXTENSIONS = {".py", ".cu", ".cuh", ".md", ".yaml", ".yml", ".toml", ".json", ".sh", ".ps1"}
SKIP_DIRS = {
    ".git",
    ".spec",
    ".venv",
    ".ruff_cache",
    ".pytest_cache",
    ".hypothesis",
    "__pycache__",
}


def _candidate_files(root: Path) -> list[Path]:
    proc = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return [
            p
            for p in root.rglob("*")
            if p.is_file() and not any(part in SKIP_DIRS for part in p.parts)
        ]
    files: list[Path] = []
    for line in proc.stdout.splitlines():
        rel = line.strip()
        if rel:
            path = root / rel
            if path.is_file():
                files.append(path)
    return files


def check_repo_hygiene(root: Path = Path(".")) -> list[str]:
    """Validate git exclusions, file-size limits, binary rules, and prose hygiene."""
    resolved = root.resolve()
    errors: list[str] = []

    for private_path in (".spec", "CONTRACT.md"):
        proc = subprocess.run(
            ["git", "ls-files", "--cached", private_path],
            cwd=resolved,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.stdout.strip():
            errors.append(f"Private path tracked in git index: {private_path}")

    gitignore = (resolved / ".gitignore").read_text(encoding="utf-8")
    exclude_path = resolved / ".git" / "info" / "exclude"
    exclude_text = exclude_path.read_text(encoding="utf-8") if exclude_path.exists() else ""
    has_private = (resolved / ".spec").exists() or (resolved / "CONTRACT.md").exists()

    for required in (".spec/", "CONTRACT.md"):
        if required not in gitignore:
            errors.append(f"Missing exclusion '{required}' in .gitignore")
        if has_private and required not in exclude_text:
            errors.append(f"Missing exclusion '{required}' in .git/info/exclude")

    total_bytes = 0
    for path in _candidate_files(resolved):
        rel = path.relative_to(resolved).as_posix()
        if rel.startswith(".spec/") or path.name in FORBIDDEN_FILES:
            errors.append(f"Forbidden file present or unignored: {rel}")
            continue
        size = path.stat().st_size
        total_bytes += size
        if size > MAX_FILE_BYTES:
            errors.append(f"File exceeds 200 KB cap ({size} bytes): {rel}")
        if path.suffix.lower() in FORBIDDEN_BINARY_SUFFIXES:
            errors.append(f"Forbidden compiled or binary artifact unignored: {rel}")
        if path.suffix.lower() not in TEXT_EXTENSIONS or rel == "scripts/check_hygiene.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        lower = text.lower()
        for bad in FORBIDDEN_STRINGS:
            if re.search(rf"\b{re.escape(bad)}\b", lower):
                errors.append(f"Forbidden reference '{bad}' found in {rel}")
        if (rel in {"README.md", "docs/PROCESS.md", "docs/report.md"}) and (
            "\u2014" in text or " -> " in text
        ):
            errors.append(f"Em-dash or prose arrow found in outward prose: {rel}")

    if total_bytes > MAX_REPO_BYTES:
        errors.append(f"Tracked/unignored repository size exceeds 2 MB ({total_bytes} bytes)")
    return errors


def main() -> int:
    errors = check_repo_hygiene(Path("."))
    if errors:
        for err in errors:
            print(f"[HYGIENE FAIL] {err}", file=sys.stderr)
        return 1
    print("[HYGIENE OK] Exclusions, file caps (<200 KB), repo cap (<2 MB), and prose rules pass.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
