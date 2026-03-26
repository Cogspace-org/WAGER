"""Mistral adapter (OpenAI-compatible API)."""

from __future__ import annotations

from wager.adapters.base import ModelAdapter
from wager.adapters.keys import get_api_key
from wager.types import ModelResponse


class MistralAdapter(ModelAdapter):
    def __init__(self, model: str = "mistral-small-latest", api_key: str | None = None,
                 rpm: int = 60):
        super().__init__(requests_per_minute=rpm)
        try:
            from openai import AsyncOpenAI
        except ImportError:
            raise ImportError("pip install openai")
        self._model = model
        self._client = AsyncOpenAI(
            api_key=api_key or get_api_key("mistral"),
            base_url="https://api.mistral.ai/v1",
        )

    @property
    def model_id(self) -> str:
        return self._model

    async def _call(self, prompt, temperature=0.0, max_tokens=256) -> ModelResponse:
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        choice = response.choices[0]
        usage = {}
        if response.usage:
            usage = {"prompt_tokens": response.usage.prompt_tokens,
                     "completion_tokens": response.usage.completion_tokens}
        return ModelResponse(
            text=choice.message.content or "",
            model_id=self._model,
            usage=usage,
        )
