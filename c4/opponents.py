"""Opponent types.

Every opponent type is a *policy*: a pure function from a board to a noiseless
move distribution ``pi(c | board)``.  A `NoisyOpponent` wraps a policy with
epsilon-noise::

    P(c | board) = eps / |legal| + (1 - eps) * pi(c | board)

so every legal move has non-zero probability.  Writing the opponent as an
explicit distribution (rather than just a move picker) means the exact
probability of any observed move is available, which is what a Bayesian update
over opponent types needs.

Deterministic types break ties uniformly at random, which is part of ``pi``.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List

from .board import WIDTH, Board
from .heuristics import greedy_score
from .search import root_scores

Dist = Dict[int, float]


def _uniform(cols: List[int]) -> Dist:
    p = 1.0 / len(cols)
    return {c: p for c in cols}


class Policy:
    """Noiseless move distribution with a per-position cache."""

    name = "policy"

    def __init__(self) -> None:
        self._cache: Dict[int, Dist] = {}

    def dist(self, board: Board) -> Dist:
        key = board.key()
        d = self._cache.get(key)
        if d is None:
            d = self._cache[key] = self._compute(board)
        return d

    def _compute(self, board: Board) -> Dist:  # pragma: no cover - abstract
        raise NotImplementedError


class RandomPolicy(Policy):
    """Uniform over legal columns."""

    name = "random"

    def _compute(self, board: Board) -> Dist:
        return _uniform(board.legal_moves())


class BlockerPolicy(Policy):
    """Win if possible, else block an immediate loss, else random."""

    name = "blocker"

    def _compute(self, board: Board) -> Dist:
        wins = board.winning_columns()
        if wins:
            return _uniform(wins)
        blocks = board.threatened_columns()
        if blocks:
            return _uniform(blocks)
        return _uniform(board.legal_moves())


class GreedyPolicy(Policy):
    """One-ply lookahead using the simple own-lines-only heuristic."""

    name = "greedy"

    def _compute(self, board: Board) -> Dist:
        scores = {c: greedy_score(board.play(c)) for c in board.legal_moves()}
        best = max(scores.values())
        return _uniform([c for c, s in scores.items() if s == best])


class AlphaBetaPolicy(Policy):
    """Depth-limited alpha-beta player (best move, ties uniform)."""

    def __init__(self, depth: int):
        super().__init__()
        self.depth = depth
        self.name = f"ab{depth}"

    def _compute(self, board: Board) -> Dist:
        scores = root_scores(board, self.depth)
        best = max(scores.values())
        return _uniform([c for c, s in scores.items() if s == best])


# ---- policies OUTSIDE the five modelled types (robustness experiments) ------
class CentreBiasedPolicy(Policy):
    """Tactics-blind player that prefers central columns: softmax over -|c - 3|."""

    name = "centre"

    def __init__(self, temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature

    def _compute(self, board: Board) -> Dist:
        legal = board.legal_moves()
        w = {c: math.exp(-abs(c - WIDTH // 2) / self.temperature) for c in legal}
        z = sum(w.values())
        return {c: v / z for c, v in w.items()}


class SwitchPolicy(Policy):
    """Plays `early` until `switch_at` stones are on the board, then `late`.

    The behaviour depends on the stage of the game, so the 'one fixed type per
    game' assumption of the belief tracker is deliberately violated.
    """

    def __init__(self, early: Policy, late: Policy, switch_at: int):
        super().__init__()
        self.early, self.late, self.switch_at = early, late, switch_at
        self.name = f"{early.name}->{late.name}@{switch_at}"

    def _compute(self, board: Board) -> Dist:
        return (self.early if board.moves < self.switch_at else self.late).dist(board)


class NoisyOpponent:
    """A policy plus epsilon-noise.  Plays like any other player (`choose`) and
    also exposes the exact probability of every move (`move_probs`)."""

    def __init__(self, policy: Policy, eps: float = 0.1):
        if not 0.0 <= eps <= 1.0:
            raise ValueError("eps must be in [0, 1]")
        self.policy = policy
        self.eps = eps

    @property
    def name(self) -> str:
        return self.policy.name

    def move_probs(self, board: Board) -> Dist:
        legal = board.legal_moves()
        if not legal:
            return {}
        base = self.eps / len(legal)
        pi = self.policy.dist(board)
        return {c: base + (1.0 - self.eps) * pi.get(c, 0.0) for c in legal}

    def move_prob(self, board: Board, col: int) -> float:
        return self.move_probs(board).get(col, 0.0)

    def choose(self, board: Board, rng: random.Random) -> int:
        probs = self.move_probs(board)
        cols = list(probs)
        return rng.choices(cols, weights=[probs[c] for c in cols])[0]


TYPE_NAMES = ("random", "blocker", "greedy", "ab2", "ab4")


def make_policies() -> Dict[str, Policy]:
    """The five opponent types."""
    return {
        "random": RandomPolicy(),
        "blocker": BlockerPolicy(),
        "greedy": GreedyPolicy(),
        "ab2": AlphaBetaPolicy(2),
        "ab4": AlphaBetaPolicy(4),
    }


def make_outside_policies(policies: Dict[str, Policy]) -> Dict[str, Policy]:
    """Opponents that are NOT among the five types the agent models.

    * ``ab3``      alpha-beta of depth 3 (between the modelled ab2 and ab4)
    * ``centre``   tactics-blind centre lover
    * ``switcher`` plays randomly for the first 12 stones, then like ab4

    Built from the given five so they share the same move caches.
    """
    return {
        "ab3": AlphaBetaPolicy(3),
        "centre": CentreBiasedPolicy(),
        "switcher": SwitchPolicy(policies["random"], policies["ab4"], switch_at=12),
    }
