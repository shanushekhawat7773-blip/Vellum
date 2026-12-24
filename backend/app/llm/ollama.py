"""Local Ollama streaming client (keeps all text on the user's machine)."""

from __future__ import annotations

import json
from collections.abc import Iterator

import httpx

from app.llm.base import BaseLLMClient, LLMProviderError

# Pooled HTTP client reuses keep-alive TCP connections to the local Ollama server.
_SHARED_CLIENT = httpx.Client(
    timeout=120.0,
    limits=httpx.Limits(max_keepalive_connections=8, max_connections=16),
)


class OllamaClient(BaseLLMClient):
    """Streams chat completions from a local Ollama server via HTTP."""

    provider_name = "ollama"
    is_external = False

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model_name: str = "llama3.1:8b",
        timeout_seconds: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self._timeout = timeout_seconds

    def stream_generate(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Stream response tokens from Ollama `/api/chat` (NDJSON)."""
        payload = {
            "model": self.model_name,
            "stream": True,
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        url = f"{self.base_url}/api/chat"

        try:
            with _SHARED_CLIENT.stream("POST", url, json=payload, timeout=self._timeout) as response:
                if response.status_code >= 400:
                    raise LLMProviderError(
                        f"Ollama returned HTTP {response.status_code} for model '{self.model_name}'."
                    )
                for line in response.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise LLMProviderError(f"Ollama error: {data['error']}")
                    message = data.get("message") or {}
                    token = message.get("content", "")
                    if token:
                        yield token
        except httpx.HTTPError as exc:
            raise LLMProviderError(
                f"Could not reach Ollama at {self.base_url}. Is Ollama running?"
            ) from exc
