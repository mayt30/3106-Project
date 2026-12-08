"""Players.  Every player has ``choose(board, rng) -> column``."""
from __future__ import annotations

import random

from .board import Board
from .search import alphabeta_best_move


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
