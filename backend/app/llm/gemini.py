"""Google Gemini API streaming client (external cloud provider)."""

from __future__ import annotations

from collections.abc import Iterator

from app.llm.base import BaseLLMClient, LLMProviderError


class GeminiClient(BaseLLMClient):
    """Streams completions from the Google Gemini API using `google-genai`."""

    provider_name = "gemini"
    is_external = True

    def __init__(self, api_key: str, model_name: str = "gemini-2.5-flash") -> None:
        self.model_name = model_name
        self._api_key = api_key

    def stream_generate(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Stream response chunks from Gemini."""
        if not self._api_key:
            raise LLMProviderError(
                "GEMINI_API_KEY is not configured in .env. Add a key or switch LLM_PROVIDER=ollama."
            )

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise LLMProviderError("The 'google-genai' package is not installed.") from exc

        try:
            client = genai.Client(api_key=self._api_key)
            stream = client.models.generate_content_stream(
                model=self.model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.1,
                ),
            )
            for chunk in stream:
                text = getattr(chunk, "text", None)
                if text:
                    yield text
        except Exception as exc:
            raise LLMProviderError(f"Gemini request failed: {exc}") from exc
