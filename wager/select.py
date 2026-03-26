"""Item selection: stratified sampling from V1 item pool."""

from __future__ import annotations

import json
import random
from pathlib import Path

from wager.types import Domain, Item


def load_v1_items(path: str | Path) -> list[Item]:
    """Load items from V1 all_split.jsonl."""
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            items.append(Item(
                item_id=d["item_id"],
                domain=Domain(d["domain"]),
                difficulty=d["difficulty"],
                question=d["question"],
                correct_answer=str(d["correct_answer"]),
                format_instruction=d.get("format_instruction", ""),
                metadata=d.get("metadata", {}),
            ))
    return items


def select_items(
    source: str | Path,
    n_per_domain: int = 50,
    n_quintiles: int = 5,
    seed: int = 42,
) -> list[Item]:
    """Select stratified subset: n_per_domain items per domain,
    balanced across difficulty quintiles.

    Returns n_per_domain * 5 items total.
    """
    rng = random.Random(seed)
    all_items = load_v1_items(source)
    per_quintile = n_per_domain // n_quintiles

    selected: list[Item] = []
    for domain in Domain:
        domain_items = sorted(
            [it for it in all_items if it.domain == domain],
            key=lambda x: x.difficulty,
        )
        n = len(domain_items)
        if n == 0:
            continue

        quintile_size = n // n_quintiles
        for q in range(n_quintiles):
            start = q * quintile_size
            end = start + quintile_size if q < n_quintiles - 1 else n
            pool = domain_items[start:end]
            picked = rng.sample(pool, min(per_quintile, len(pool)))
            selected.extend(picked)

    return selected


def save_items(items: list[Item], path: str | Path) -> None:
    """Save items to JSONL."""
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            d = {
                "item_id": it.item_id,
                "domain": it.domain.value,
                "difficulty": it.difficulty,
                "question": it.question,
                "correct_answer": it.correct_answer,
                "format_instruction": it.format_instruction,
                "metadata": it.metadata,
            }
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def load_items(path: str | Path) -> list[Item]:
    """Load items from bet JSONL."""
    return load_v1_items(path)  # same format
