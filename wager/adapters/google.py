"""Google adapter (Gemini models)."""

from __future__ import annotations

from wager.adapters.base import ModelAdapter
from wager.adapters.keys import get_api_key
from wager.types import ModelResponse


class GoogleAdapter(ModelAdapter):
    def __init__(self, model: str = "gemini-3.0-flash", api_key: str | None = None,
                 rpm: int = 20):
        super().__init__(requests_per_minute=rpm)
        try:
            from google import genai
        except ImportError:
            raise ImportError("pip install google-genai")
        self._model = model
        self._client = genai.Client(api_key=api_key or get_api_key("google"))

    @property
    def model_id(self) -> str:
        return self._model

    async def _call(self, prompt, temperature=0.0, max_tokens=256) -> ModelResponse:
        from google.genai import types
        import asyncio

        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: self._client.models.generate_content(
                model=self._model, contents=prompt, config=config,
            ),
        )
        text = ""
        if response.candidates and response.candidates[0].content:
            parts = response.candidates[0].content.parts
            if parts:
                text = parts[0].text or ""
        usage = {}
        if response.usage_metadata:
            usage = {"prompt_tokens": response.usage_metadata.prompt_token_count or 0,
                     "completion_tokens": response.usage_metadata.candidates_token_count or 0}
        return ModelResponse(text=text, model_id=self._model, usage=usage)
