"""Engine adapter boundary.

The core only needs one operation: send messages, get a completion. KV access is an
optional capability; the text tier works with `kv_ops="none"`.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass
class Capabilities:
    max_context_tokens: int = 8192
    kv_bytes_per_token: float = 0.0
    kv_ops: str = "none"  # none | coarse_offload | block_rw | block_prefetch | block_compress
    attention: str = "full"  # full | mla | sliding_window | hybrid_ssm


class OpenAIAdapter:
    """Text-tier adapter for any OpenAI-compatible /v1/chat/completions server
    (ollama, llama.cpp's server, vLLM, ...). It does not touch KV state."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: float = 120,
        capabilities: Capabilities | None = None,
        max_tokens: int = 512,
    ):
        self.base_url = base_url.rstrip("/")
        self.url = self.base_url + ("/chat/completions" if self.base_url.endswith("/v1") else "/v1/chat/completions")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.capabilities = capabilities or Capabilities()

    def complete(self, messages: list[dict], max_tokens: int | None = None) -> str:
        limit = self.max_tokens if max_tokens is None else max_tokens
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": limit,
        }
        data = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                out = json.load(resp)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            raise RuntimeError(f"engine HTTP {exc.code}: {body[:500]}") from exc
        return out["choices"][0]["message"]["content"]