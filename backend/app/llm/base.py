"""Abstract interface for swappable LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator


class LLMProviderError(RuntimeError):
    """Raised when the active LLM provider fails or is misconfigured."""


class BaseLLMClient(ABC):
    """Common interface implemented by Gemini and Ollama clients."""

    provider_name: str
    model_name: str
    is_external: bool

    @abstractmethod
    def stream_generate(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Yield generated text tokens/chunks incrementally."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Collect the full streamed response into one string."""
        return "".join(self.stream_generate(system_prompt, user_prompt))
