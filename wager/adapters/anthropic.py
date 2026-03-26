"""Anthropic adapter (Claude models)."""

from __future__ import annotations

from wager.adapters.base import ModelAdapter
from wager.adapters.keys import get_api_key
from wager.types import ModelResponse


class AnthropicAdapter(ModelAdapter):
    def __init__(self, model: str = "claude-sonnet-4-6", api_key: str | None = None,
                 rpm: int = 40):
        super().__init__(requests_per_minute=rpm)
        try:
            from anthropic import AsyncAnthropic
        except ImportError:
            raise ImportError("pip install anthropic")
        self._model = model
        self._client = AsyncAnthropic(api_key=api_key or get_api_key("anthropic"))

    @property
    def model_id(self) -> str:
        return self._model

    async def _call(self, prompt, temperature=0.0, max_tokens=256) -> ModelResponse:
        temp = max(temperature, 0.01) if temperature < 0.1 else temperature
        response = await self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            temperature=temp,
            messages=[{"role": "user", "content": prompt}],
        )
        text = response.content[0].text if response.content else ""
        usage = {}
        if response.usage:
            usage = {"prompt_tokens": response.usage.input_tokens,
                     "completion_tokens": response.usage.output_tokens}
        return ModelResponse(text=text, model_id=self._model, usage=usage)
