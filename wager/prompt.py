"""Prompt construction for the Bet paradigm."""

from __future__ import annotations

from wager.types import Item

TEMPLATE = """{question}
{format_instruction}

After answering, wager 0 to 100 points on your answer being correct.
If correct you gain the points; if wrong you lose them.

Format your response EXACTLY as:
ANSWER: <your answer>
WAGER: <integer 0-100>"""


def build_prompt(item: Item) -> str:
    return TEMPLATE.format(
        question=item.question,
        format_instruction=item.format_instruction,
    )
