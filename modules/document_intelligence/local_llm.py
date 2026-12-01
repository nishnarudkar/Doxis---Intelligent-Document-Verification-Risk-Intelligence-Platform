"""Minimal local Ollama client using the standard library (no hosted API)."""

from __future__ import annotations
import json
import urllib.error
import urllib.request
from typing import Any
from config.settings import OLLAMA_BASE_URL, OLLAMA_TEXT_MODEL


class LocalLLMError(RuntimeError):
    pass


def generate_json(prompt: str, model: str = OLLAMA_TEXT_MODEL, timeout: int = 120) -> dict[str, Any]:
    payload = {"model": model, "prompt": prompt, "stream": False, "format": "json",
               "options": {"temperature": 0}}
    request = urllib.request.Request(
        f"{OLLAMA_BASE_URL.rstrip('/')}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
        return json.loads(result.get("response", "{}"))
    except urllib.error.URLError as exc:
        raise LocalLLMError(f"Cannot reach local Ollama at {OLLAMA_BASE_URL}: {exc}") from exc
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise LocalLLMError(f"Ollama returned an invalid JSON response: {exc}") from exc
