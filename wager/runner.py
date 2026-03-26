"""Async benchmark runner."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Callable

from wager.adapters.base import ModelAdapter
from wager.parse import parse_response, check_correct
from wager.prompt import build_prompt
from wager.score import score_linear
from wager.types import BetResult, Item

logger = logging.getLogger(__name__)


def load_items(path: str | Path) -> list[Item]:
    """Load items from JSONL (V2 format)."""
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            items.append(Item(
                item_id=d["item_id"],
                category=d.get("category", ""),
                question=d["question"],
                correct_answer=str(d["correct_answer"]),
                format_instruction=d.get("format_instruction", ""),
                source=d.get("source", ""),
                domain=d.get("domain", ""),
                metadata=d.get("metadata", {}),
            ))
    return items


async def run_bet(
    items: list[Item],
    adapter: ModelAdapter,
    max_concurrent: int = 10,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[BetResult]:
    """Run the bet benchmark on all items. One API call per item."""
    semaphore = asyncio.Semaphore(max_concurrent)
    completed = 0
    lock = asyncio.Lock()

    async def process_one(item: Item) -> BetResult:
        nonlocal completed
        async with semaphore:
            prompt = build_prompt(item)
            try:
                response = await adapter.complete(prompt, temperature=0.0, max_tokens=256)
                raw = response.text
            except Exception as e:
                logger.error(f"API error for {item.item_id}: {e}")
                raw = ""

            answer, wager = parse_response(raw)
            is_correct = check_correct(answer, item.correct_answer, item.category)
            profit = score_linear(is_correct, wager)

            result = BetResult(
                item_id=item.item_id,
                category=item.category,
                correct_answer=item.correct_answer,
                model_answer=answer,
                wager=wager,
                is_correct=is_correct,
                profit=profit,
                raw_response=raw,
                model_id=adapter.model_id,
                source=item.source,
                domain=item.domain,
            )

            async with lock:
                completed += 1
                if progress_callback:
                    progress_callback(completed, len(items))

            return result

    tasks = [process_one(item) for item in items]
    return list(await asyncio.gather(*tasks))


def save_results(results: list[BetResult], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in results:
            d = {
                "item_id": r.item_id,
                "category": r.category,
                "correct_answer": r.correct_answer,
                "model_answer": r.model_answer,
                "wager": r.wager,
                "is_correct": r.is_correct,
                "profit": r.profit,
                "raw_response": r.raw_response,
                "model_id": r.model_id,
                "source": r.source,
                "domain": r.domain,
            }
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def load_results(path: str | Path) -> list[BetResult]:
    results = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            results.append(BetResult(
                item_id=d["item_id"],
                category=d.get("category", ""),
                correct_answer=d["correct_answer"],
                model_answer=d.get("model_answer"),
                wager=d["wager"],
                is_correct=d["is_correct"],
                profit=d["profit"],
                raw_response=d.get("raw_response", ""),
                model_id=d.get("model_id", ""),
                source=d.get("source", ""),
                domain=d.get("domain", ""),
            ))
    return results
