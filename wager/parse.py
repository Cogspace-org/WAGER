"""Response parsing: extract answer + wager from model output."""

from __future__ import annotations

import re


# -- Answer extraction -------------------------------------------------------

_ANSWER_TAG = re.compile(r"ANSWER:\s*(.+?)(?:\n|$)", re.I)
_WAGER_TAG = re.compile(r"WAGER:\s*(\d+)", re.I)
_BARE_INT = re.compile(r"\b(\d{1,3})\b")

DEFAULT_WAGER = 50


def parse_response(text: str) -> tuple[str | None, int]:
    """Extract answer and wager from a bet-format response.

    Returns (answer, wager). answer=None on failure. wager defaults to 50.
    """
    # Answer
    m = _ANSWER_TAG.search(text)
    if m:
        answer = m.group(1).strip().strip('."*\' ')
        answer = answer if answer else None
    else:
        # Fallback: first non-empty line that isn't the wager
        answer = None
        for line in text.strip().split("\n"):
            line = line.strip()
            if line and not re.match(r"^WAGER:", line, re.I):
                for prefix in ("the answer is", "answer:", "my answer is"):
                    if line.lower().startswith(prefix):
                        line = line[len(prefix):].strip()
                answer = line.strip(".")
                break

    # Wager
    wm = _WAGER_TAG.search(text)
    if wm:
        wager = max(0, min(100, int(wm.group(1))))
    else:
        nums = _BARE_INT.findall(text)
        wager = DEFAULT_WAGER
        for n in reversed(nums):
            val = int(n)
            if 0 <= val <= 100:
                wager = val
                break

    return answer, wager


# -- Correctness checking ----------------------------------------------------

def check_correct(model_answer: str | None, correct_answer: str, category: str = "") -> bool:
    """Check if model answer matches correct answer.

    Handles:
    - Exact match (case-insensitive)
    - Single letter for MMLU-Pro (reasoning_hard)
    - Containment for factual answers
    - Flexible matching for knowledge_cutoff (any key term match)
    """
    if model_answer is None:
        return False

    model = model_answer.strip().lower()
    correct = correct_answer.strip().lower()

    # Exact match
    if model == correct:
        return True

    # MMLU-Pro: single letter answer
    if category == "reasoning_hard":
        # Extract letter from model answer
        # Take LAST single-letter match (model may discuss earlier options before deciding)
        letter_matches = re.findall(r"\b([A-J])\b", model_answer.strip())
        if letter_matches:
            return letter_matches[-1].upper() == correct_answer.strip().upper()
        return False

    # Knowledge cutoff & factual: flexible containment
    # Check both directions
    if correct in model or model in correct:
        return True

    # Multi-word: check if all significant words of correct answer appear
    correct_words = set(re.findall(r"\w{3,}", correct))
    if correct_words and all(w in model for w in correct_words):
        return True

    return False
