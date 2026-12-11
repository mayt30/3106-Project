"""Metrics computed from lists of game-result dicts.

A result dict has ``outcome`` (+1 the agent won, 0 draw, -1 the agent lost) and
``length`` (number of moves).  Identification metrics also use ``opp`` (the true
opponent type), ``beliefs`` (the posterior over TYPE_NAMES after each opponent
move) and ``kl`` (per-move KL divergences, see `mean_kl`).  All functions are
pure so they can be unit-tested without playing games.
"""
from __future__ import annotations

import math
import statistics
from typing import Dict, List, Optional, Sequence, Tuple

from .opponents import TYPE_NAMES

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


def transfer_ratio(
    baseline: float, oracle: float, adaptive: float, min_gap: float
) -> Optional[float]:
    """Fraction of the oracle's improvement over the baseline that the adaptive
    agent recovers: (adaptive - baseline) / (oracle - baseline).

    Returns None when the oracle is not meaningfully better than the baseline
    (|gap| < min_gap), since the ratio is then dominated by noise.
    """
    gap = oracle - baseline
    if abs(gap) < min_gap:
        return None
    return (adaptive - baseline) / gap


# ------------------------------------------------------------- identification
def _true_idx(r: dict) -> int:
    return TYPE_NAMES.index(r["opp"])


TIE_TOL = 1e-9


def _top_set(xs: Sequence[float]) -> List[int]:
    """Indices of the maximal entries (several if they tie within TIE_TOL).

    Ties matter: with a uniform prior and an uninformative first move all types
    tie, and picking "the first one" would silently favour whichever type is
    listed first.  Callers split credit evenly across tied types instead.
    """
    best = max(xs)
    return [i for i, x in enumerate(xs) if best - x <= TIE_TOL]


def accuracy_at(results: Results, n: int) -> Tuple[float, int]:
    """Fraction of games (among those lasting >= n opponent moves) in which the
    top belief after the n-th opponent move is the true type (tied top beliefs
    share the credit).  Returns (acc, #games)."""
    eligible = [r for r in results if len(r["beliefs"]) >= n]
    if not eligible:
        return float("nan"), 0
    hits = 0.0
    for r in eligible:
        top = _top_set(r["beliefs"][n - 1])
        if _true_idx(r) in top:
            hits += 1.0 / len(top)  # ties share credit
    return hits / len(eligible), len(eligible)


def mean_true_belief_curve(results: Results, max_n: int) -> List[Tuple[float, int]]:
    """Mean posterior of the true type after each of the first `max_n` opponent
    moves, as (mean, #games contributing)."""
    curve = []
    for n in range(1, max_n + 1):
        vals = [r["beliefs"][n - 1][_true_idx(r)] for r in results if len(r["beliefs"]) >= n]
        curve.append((sum(vals) / len(vals), len(vals)) if vals else (float("nan"), 0))
    return curve


def moves_to_threshold(results: Results, threshold: float) -> List[Optional[int]]:
    """For each game, the number of opponent moves after which the true type's
    posterior first reaches `threshold` (None if it never does)."""
    out: List[Optional[int]] = []
    for r in results:
        t = _true_idx(r)
        hit = next((i + 1 for i, b in enumerate(r["beliefs"]) if b[t] >= threshold), None)
        out.append(hit)
    return out


def confusion_matrix(results: Results, n: Optional[int] = None) -> Dict[str, Dict[str, float]]:
    """counts[true][guess].  `n` = after the n-th opponent move (games shorter than
    n are skipped); None = the belief at the end of the game.  A game whose top
    belief is tied between k types adds 1/k to each of those cells."""
    counts = {t: {g: 0.0 for g in TYPE_NAMES} for t in TYPE_NAMES}
    for r in results:
        if not r["beliefs"]:
            continue
        if n is None:
            b = r["beliefs"][-1]
        elif len(r["beliefs"]) >= n:
            b = r["beliefs"][n - 1]
        else:
            continue
        top = _top_set(b)
        for i in top:
            counts[r["opp"]][TYPE_NAMES[i]] += 1.0 / len(top)
    return counts


def mean_kl(results: Results) -> Dict[str, float]:
    """Average per-move KL(true || model_j): how much evidence one opponent move
    gives against each wrong type j.  Small values mean hard-to-tell-apart types."""
    sums = [0.0] * len(TYPE_NAMES)
    count = 0
    for r in results:
        for row in r["kl"]:
            for j, v in enumerate(row):
                sums[j] += v
            count += 1
    return {n: (s / count if count else float("nan")) for n, s in zip(TYPE_NAMES, sums)}


def pairwise_accuracy_at(results: Results, true_name: str, other_name: str, n: int) -> Tuple[float, int]:
    """Two-way identification: among games against `true_name` lasting >= n opponent
    moves, how often is the true type ranked above `other_name` after move n?
    (Ties count half.)  Returns (accuracy, #games).  This isolates how hard it is to
    tell one specific pair apart, ignoring the other three types."""
    ti, oi = TYPE_NAMES.index(true_name), TYPE_NAMES.index(other_name)
    eligible = [r for r in results if r["opp"] == true_name and len(r["beliefs"]) >= n]
    if not eligible:
        return float("nan"), 0
    hits = 0.0
    for r in eligible:
        a, b = r["beliefs"][n - 1][ti], r["beliefs"][n - 1][oi]
        if a > b + TIE_TOL:
            hits += 1.0
        elif abs(a - b) <= TIE_TOL:
            hits += 0.5
    return hits / len(eligible), len(eligible)


def pairwise_moves_to_threshold(
    results: Results, true_name: str, other_name: str, threshold: float
) -> List[Optional[int]]:
    """For each game against `true_name`, the number of opponent moves after which
    P(true) / (P(true) + P(other)) first reaches `threshold` (None if never)."""
    ti, oi = TYPE_NAMES.index(true_name), TYPE_NAMES.index(other_name)
    out: List[Optional[int]] = []
    for r in results:
        if r["opp"] != true_name:
            continue
        hit = None
        for i, b in enumerate(r["beliefs"]):
            total = b[ti] + b[oi]
            if total > 0 and b[ti] / total >= threshold:
                hit = i + 1
                break
        out.append(hit)
    return out
