"""Metrics computed from lists of game-result dicts.

A result dict has ``outcome`` (+1 the agent won, 0 draw, -1 the agent lost) and
``length`` (number of moves).  All functions are pure so they can be unit-tested
without playing games.
"""
from __future__ import annotations

import math
import statistics
from typing import List, Optional, Sequence, Tuple

Results = Sequence[dict]


def wdl(results: Results) -> Tuple[int, int, int]:
    """(wins, draws, losses) from the agent's point of view."""
    w = sum(1 for r in results if r["outcome"] == 1)
    d = sum(1 for r in results if r["outcome"] == 0)
    return w, d, len(results) - w - d


def game_scores(results: Results) -> List[float]:
    """1 for a win, 0.5 for a draw, 0 for a loss."""
    return [(r["outcome"] + 1) / 2 for r in results]


def mean_ci(values: Sequence[float]) -> Tuple[float, float]:
    """Mean and half-width of a normal-approximation 95% confidence interval."""
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    mean = sum(values) / n
    if n < 2:
        return mean, float("nan")
    return mean, 1.96 * statistics.stdev(values) / math.sqrt(n)


def mean_win_length(results: Results) -> Optional[float]:
    """Average number of moves in the games the agent won (None if it won none)."""
    lengths = [r["length"] for r in results if r["outcome"] == 1]
    return sum(lengths) / len(lengths) if lengths else None
