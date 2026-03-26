"""Abstract model adapter with rate limiting and retry."""

from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod

from wager.types import ModelResponse

logger = logging.getLogger(__name__)


class RateLimiter:
    """Token-bucket rate limiter for API calls."""

    def __init__(self, requests_per_minute: int = 50):
        self._interval = 60.0 / requests_per_minute
        self._lock = asyncio.Lock()
        self._last_call = 0.0

    async def acquire(self):
        async with self._lock:
            now = time.monotonic()
            wait = self._interval - (now - self._last_call)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_call = time.monotonic()


class ModelAdapter(ABC):
    """Base class for model adapters."""

    def __init__(self, requests_per_minute: int = 40, max_retries: int = 3):
        self._rate_limiter = RateLimiter(requests_per_minute)
        self._max_retries = max_retries

    @property
    @abstractmethod
    def model_id(self) -> str: ...

    @abstractmethod
    async def _call(
        self, prompt: str, temperature: float, max_tokens: int,
    ) -> ModelResponse: ...

    async def complete(
        self, prompt: str, temperature: float = 0.0, max_tokens: int = 256,
    ) -> ModelResponse:
        """Send prompt with rate limiting and retry."""
        for attempt in range(self._max_retries):
            await self._rate_limiter.acquire()
            try:
                return await self._call(prompt, temperature, max_tokens)
            except Exception as e:
                err = str(e).lower()
                if any(k in err for k in ("rate", "429", "quota", "529", "overload")):
                    wait = 2 ** attempt * 5
                    logger.warning(f"Rate limited ({self.model_id}), retry in {wait}s")
                    await asyncio.sleep(wait)
                elif attempt < self._max_retries - 1:
                    await asyncio.sleep(2)
                else:
                    raise
        raise RuntimeError(f"Max retries exceeded for {self.model_id}")
