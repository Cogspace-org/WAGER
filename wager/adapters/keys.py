"""Load API keys from api_keys.json."""

from __future__ import annotations

import json
from pathlib import Path

_KEYS_PATH = Path(__file__).parent.parent.parent / "api_keys.json"


def load_api_keys() -> dict[str, str]:
    if not _KEYS_PATH.exists():
        return {}
    with open(_KEYS_PATH) as f:
        return json.load(f)


def get_api_key(provider: str) -> str | None:
    key = load_api_keys().get(provider, "")
    return key if key else None
