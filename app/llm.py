"""LLM client interface and OpenAI/Groq-compatible implementation."""

import os
from abc import ABC, abstractmethod


class LLMClient(ABC):
    """Abstract LLM provider client called only on cache misses or skipped queries."""

    @abstractmethod
    def generate(self, prompt: str, namespace: str) -> str:
        """Generate an answer for the given prompt."""


class OpenAILLMClient(LLMClient):
    """OpenAI-compatible chat completion client (supports OpenAI and Groq)."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "llama-3.1-8b-instant",
        temperature: float = 0.0,
    ) -> None:
        self._api_key = os.getenv("GROQ_API_KEY") or api_key
        self._model_name = os.getenv("LLM_MODEL_NAME") or model_name
        self._temperature = temperature
        self._client = None

    def _get_client(self):
        if self._client is None:
            if not self._api_key:
                raise RuntimeError(
                    "GROQ_API_KEY or OPENAI_API_KEY is not set. Add it to your .env file."
                )
            from openai import OpenAI

            is_groq = os.getenv("LLM_PROVIDER", "").lower() == "groq" or self._api_key.startswith("gsk_")
            base_url = "https://api.groq.com/openai/v1" if is_groq else None

            self._client = OpenAI(api_key=self._api_key, base_url=base_url)
        return self._client

    def generate(self, prompt: str, namespace: str) -> str:
        """Call Chat Completions API and return the text answer."""
        client = self._get_client()
        response = client.chat.completions.create(
            model=self._model_name,
            temperature=self._temperature,
            messages=[
                {
                    "role": "system",
                    "content": "You are a concise, accurate assistant. Answer clearly.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        content = response.choices[0].message.content
        return (content or "").strip()