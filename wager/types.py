"""Core types for WAGER."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Item:
    """A benchmark item."""

    item_id: str
    category: str  # factual_hard, reasoning_hard, knowledge_cutoff, v1_empirical
    question: str
    correct_answer: str
    format_instruction: str
    source: str = ""  # SimpleQA, MMLU-Pro, crafted_2026, V1
    domain: str = ""  # topic/subject within category
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelResponse:
    """Raw response from a model adapter."""

    text: str
    model_id: str = ""
    usage: dict[str, int] = field(default_factory=dict)


@dataclass
class BetResult:
    """One model response to one item."""

    item_id: str
    category: str
    correct_answer: str
    model_answer: str | None  # None = parse failure
    wager: int  # 0-100, clamped
    is_correct: bool
    profit: int  # +wager if correct, -wager if wrong
    raw_response: str
    model_id: str = ""
    source: str = ""
    domain: str = ""


@dataclass
class RunSummary:
    """Aggregate stats for one model run."""

    model_id: str
    n_items: int
    n_correct: int
    accuracy: float
    total_profit: int
    mean_wager: float
    mean_wager_correct: float
    mean_wager_wrong: float
    discrimination: float  # mean_wager_correct - mean_wager_wrong
    per_category: dict[str, dict] = field(default_factory=dict)
