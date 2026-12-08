"""Players.  Every player has ``choose(board, rng) -> column``.

A player may also define ``reset()`` (called at the start of each game) and
``observe(board_before, col)`` (called after the *other* player moves); the game
loop calls them if present.

* `MinimaxAgent`   (A1) assumes the opponent always plays the minimax-best move.
* `KnownTypeAgent` (A2) is told the opponent's true type and plans against its
  exact move distribution with expectimax.  It is the upper bound on what
  opponent modelling can buy.
* `AdaptiveAgent`  starts with a uniform belief over the five types, updates it
  after each opponent move, and runs the same expectimax against the
  belief-weighted mixture of the types' move distributions.

All three search to the same depth with the same utilities, so the only
difference between them is the model of the opponent.
"""
from __future__ import annotations

import random
from typing import Dict, Mapping, Optional

from .belief import BeliefTracker
from .board import Board
from .opponents import NoisyOpponent
from .search import Expectimax, alphabeta_best_move


class RandomAgent:
    """Uniformly random legal moves (a simple sparring partner for testing)."""

    name = "random"

    def choose(self, board: Board, rng: random.Random) -> int:
        return rng.choice(board.legal_moves())


class MinimaxAgent:
    """Depth-limited alpha-beta: assumes the opponent always plays its best move."""

    def __init__(self, depth: int = 4):
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.depth = depth
        self.name = f"minimax(depth={depth})"

    def choose(self, board: Board, rng: random.Random) -> int:
        return alphabeta_best_move(board, self.depth)


class KnownTypeAgent:
    """A2: expectimax against the true opponent model."""

    def __init__(self, opponent_model: NoisyOpponent, depth: int = 4):
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.model = opponent_model
        self.depth = depth
        self.name = f"known({opponent_model.name},depth={depth})"

    def choose(self, board: Board, rng: random.Random) -> int:
        return Expectimax(self.depth, self.model.move_probs).best_move(board)[0]


class AdaptiveAgent:
    """Bayesian opponent-modelling agent."""

    def __init__(
        self,
        models: Mapping[str, NoisyOpponent],
        depth: int = 4,
        prior: Optional[Mapping[str, float]] = None,
    ):
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.depth = depth
        self.belief = BeliefTracker(models, prior)
        self.name = f"adaptive(depth={depth})"

    def reset(self) -> None:
        self.belief.reset()

    def observe(self, board_before: Board, col: int) -> None:
        self.belief.update(board_before, col)

    def choose(self, board: Board, rng: random.Random) -> int:
        # Plan against the *current* belief, treated as fixed during the search.
        post: Dict[str, float] = self.belief.posterior
        search = Expectimax(self.depth, lambda b: self.belief.predict(b, post))
        return search.best_move(board)[0]
