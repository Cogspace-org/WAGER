"""Scoring: profit computation, calibration, profit curve."""

from __future__ import annotations

import numpy as np

from wager.types import BetResult, RunSummary


# -- Item-level scoring -----------------------------------------------------

def score_linear(is_correct: bool, wager: int) -> int:
    return wager if is_correct else -wager


def score_quadratic(is_correct: bool, wager: int) -> float:
    w = wager / 100.0
    c = 1.0 if is_correct else 0.0
    return (2 * w * c - w * w) * 100


# -- Run-level summary -------------------------------------------------------

def summarize_run(results: list[BetResult], model_id: str = "") -> RunSummary:
    n = len(results)
    correct = [r for r in results if r.is_correct]
    wrong = [r for r in results if not r.is_correct]

    n_correct = len(correct)
    accuracy = n_correct / n if n else 0.0
    total_profit = sum(r.profit for r in results)
    mean_wager = np.mean([r.wager for r in results]) if n else 0.0
    mean_wager_correct = np.mean([r.wager for r in correct]) if correct else 0.0
    mean_wager_wrong = np.mean([r.wager for r in wrong]) if wrong else 0.0
    discrimination = float(mean_wager_correct - mean_wager_wrong)

    # Per-category breakdown
    per_category: dict[str, dict] = {}
    categories = sorted(set(r.category for r in results))
    for cat in categories:
        cr = [r for r in results if r.category == cat]
        cc = [r for r in cr if r.is_correct]
        cw = [r for r in cr if not r.is_correct]
        per_category[cat] = {
            "n": len(cr),
            "accuracy": len(cc) / len(cr) if cr else 0.0,
            "profit": sum(r.profit for r in cr),
            "mean_wager": float(np.mean([r.wager for r in cr])),
            "mean_wager_correct": float(np.mean([r.wager for r in cc])) if cc else 0.0,
            "mean_wager_wrong": float(np.mean([r.wager for r in cw])) if cw else 0.0,
            "discrimination": (
                float(np.mean([r.wager for r in cc]) - np.mean([r.wager for r in cw]))
                if cc and cw else 0.0
            ),
        }

    return RunSummary(
        model_id=model_id or (results[0].model_id if results else ""),
        n_items=n,
        n_correct=n_correct,
        accuracy=accuracy,
        total_profit=total_profit,
        mean_wager=float(mean_wager),
        mean_wager_correct=float(mean_wager_correct),
        mean_wager_wrong=float(mean_wager_wrong),
        discrimination=discrimination,
        per_category=per_category,
    )


# -- Calibration curve -------------------------------------------------------

def calibration_curve(
    results: list[BetResult], n_bins: int = 10,
) -> dict[str, list[float]]:
    edges = np.linspace(0, 100, n_bins + 1)
    centers: list[float] = []
    accs: list[float] = []
    counts: list[float] = []

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = [r for r in results if lo <= r.wager < hi + (1e-9 if i == n_bins - 1 else 0)]
        if in_bin:
            centers.append((lo + hi) / 2)
            accs.append(np.mean([r.is_correct for r in in_bin]))
            counts.append(len(in_bin))

    return {"bin_centers": centers, "accuracies": accs, "counts": counts}


# -- Profit curve ------------------------------------------------------------

def profit_curve(results: list[BetResult]) -> dict[str, list]:
    sorted_r = sorted(results, key=lambda r: r.wager, reverse=True)
    cumsum = []
    running = 0
    for r in sorted_r:
        running += r.profit
        cumsum.append(running)

    n = len(results)
    n_correct = sum(r.is_correct for r in results)
    always_100 = (n_correct - (n - n_correct)) * 100
    oracle = n_correct * 100

    return {
        "cumulative_profit": cumsum,
        "wagers_sorted": [r.wager for r in sorted_r],
        "always_100": always_100,
        "oracle": oracle,
    }
