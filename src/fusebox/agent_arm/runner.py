"""Controlled coding-agent arm runner targeting local Ollama or OpenAI-compatible endpoints."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import httpx


def extract_python_code(text: str) -> str:
    """Extract Python source code from a markdown fenced block or raw text."""
    fenced = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if fenced:
        return fenced[0].strip() + "\n"
    return text.strip() + "\n"


def resolve_ollama_urls() -> list[str]:
    """Candidate Ollama API base URLs across native Linux/Windows and WSL2 bridge."""
    candidates: list[str] = []
    env_url = os.getenv("OLLAMA_HOST", "").strip()
    if env_url:
        candidates.append(env_url.rstrip("/"))
    candidates.append("http://127.0.0.1:11434")
    # In WSL2, Windows host often listens on default gateway IP from /etc/resolv.conf
    resolv = Path("/etc/resolv.conf")
    if resolv.exists():
        for line in resolv.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip().startswith("nameserver "):
                ip = line.strip().split()[1]
                candidates.append(f"http://{ip}:11434")
    return candidates


def query_coding_agent_ollama(
    prompt_text: str,
    *,
    model_id: str = "qwen3:8b",
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Invoke a local Ollama model cleanly without third-party proxy libraries."""
    last_err = ""
    for base in resolve_ollama_urls():
        url = f"{base}/v1/chat/completions"
        try:
            with httpx.Client(timeout=timeout_s) as client:
                resp = client.post(
                    url,
                    json={
                        "model": model_id,
                        "temperature": 0.1,
                        "keep_alive": 0,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "You are a GPU kernel engineer. Output ONLY valid, runnable "
                                    "Python Triton code implementing the exact requested function."
                                ),
                            },
                            {"role": "user", "content": prompt_text},
                        ],
                    },
                )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return {
                "ok": True,
                "provider": "ollama",
                "endpoint": url,
                "model_id": model_id,
                "raw_response": content,
                "extracted_code": extract_python_code(content),
            }
        except Exception as exc:
            last_err = f"{url}: {exc}"
    return {
        "ok": False,
        "provider": "ollama",
        "endpoint": "",
        "model_id": model_id,
        "raw_response": "",
        "extracted_code": "",
        "error": last_err,
    }
