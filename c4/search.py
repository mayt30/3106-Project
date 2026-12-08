"""Game-tree search: alpha-beta (assumes a perfect opponent) and expectimax
(plans against a probabilistic opponent model).

Values are utilities in [-1, 1] from the point of view of the player to move:

* a win after `n` stones are on the board is worth ``1 - 0.001 * n`` (so faster
  wins are better, and slower losses are better),
* a draw is 0,
* a non-terminal leaf is ``0.9 * tanh(heuristic / HEURISTIC_SCALE)``, which stays
  strictly inside the range of any terminal value.

Bounding the heuristic matters for expectimax, which averages values: an
unbounded heuristic would let small-probability wins dominate.  Using the same
utilities in both searches keeps comparisons between agents fair; only the model
of the opponent differs.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Tuple

from .board import SIZE, Board
from .heuristics import heuristic

HEURISTIC_SCALE = 30.0
LEAF_LIMIT = 0.9
INF = float("inf")

# A model of the opponent: board -> probability of each column the opponent may play.
OpponentModel = Callable[[Board], Dict[int, float]]


def win_value(stones_after_win: int) -> float:
    """Utility (for the winner) of winning when `stones_after_win` are on the board."""
    return 1.0 - 0.001 * stones_after_win


def leaf_value(board: Board) -> float:
    """Heuristic utility for the player to move at a non-terminal leaf."""
    return LEAF_LIMIT * math.tanh(heuristic(board) / HEURISTIC_SCALE)


def negamax(board: Board, depth: int, alpha: float, beta: float) -> float:
    """Alpha-beta value of `board` for the player to move, searching `depth` plies."""
    if board.moves == SIZE:
        return 0.0
    if depth == 0:
        return leaf_value(board)
    moves = board.ordered_moves()
    for c in moves:  # an immediate win ends the search at this node
        if board.is_winning_move(c):
            return win_value(board.moves + 1)
    best = -INF
    for c in moves:
        v = -negamax(board.play(c), depth - 1, -beta, -alpha)
        if v > best:
            best = v
            if v > alpha:
                alpha = v
                if alpha >= beta:
                    break
    return best


def root_scores(board: Board, depth: int) -> Dict[int, float]:
    """Exact minimax value of every legal move (full window, no root pruning)."""
    scores = {}
    for c in board.legal_moves():
        if board.is_winning_move(c):
            scores[c] = win_value(board.moves + 1)
        else:
            scores[c] = -negamax(board.play(c), depth - 1, -INF, INF)
    return scores


def alphabeta_best_move(board: Board, depth: int) -> int:
    """Best move for a depth-limited minimax player (ties go to the centre)."""
    best_move, best, alpha = -1, -INF, -INF
    for c in board.ordered_moves():
        if board.is_winning_move(c):
            return c
        v = -negamax(board.play(c), depth - 1, -INF, -alpha)
        if v > best:
            best, best_move = v, c
            alpha = max(alpha, v)
    return best_move


# --------------------------------------------------------------------------
# Expectimax against an opponent model
# --------------------------------------------------------------------------
class Expectimax:
    """Depth-limited expectimax.

    The agent maximises; at opponent nodes the value is the expectation over the
    move distribution returned by `opponent_model(board)`.  All values are from
    the agent's point of view.  `depth` counts plies (agent and opponent moves).
    """

    def __init__(self, depth: int, opponent_model: OpponentModel):
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.depth = depth
        self.model = opponent_model
        self._memo: Dict[Tuple[int, int], float] = {}

    def best_move(self, board: Board) -> Tuple[int, float]:
        """Return (column, expected utility).  Ties go to the centre."""
        self._memo = {}
        best_move, best = -1, -INF
        for c in board.ordered_moves():
            if board.is_winning_move(c):
                return c, win_value(board.moves + 1)
            v = self._opp_value(board.play(c), self.depth - 1)
            if v > best:
                best, best_move = v, c
        return best_move, best

    def move_values(self, board: Board) -> Dict[int, float]:
        """Expected utility of every legal move (used by the demo)."""
        self._memo = {}
        values = {}
        for c in board.legal_moves():
            if board.is_winning_move(c):
                values[c] = win_value(board.moves + 1)
            else:
                values[c] = self._opp_value(board.play(c), self.depth - 1)
        return values

    # -- internals ---------------------------------------------------------
    def _agent_value(self, board: Board, depth: int) -> float:
        """Agent to move."""
        if board.moves == SIZE:
            return 0.0
        key = (board.key(), depth)
        cached = self._memo.get(key)
        if cached is not None:
            return cached
        if depth == 0:
            v = leaf_value(board)
        else:
            moves = board.ordered_moves()
            v = None
            for c in moves:
                if board.is_winning_move(c):
                    v = win_value(board.moves + 1)
                    break
            if v is None:
                v = max(self._opp_value(board.play(c), depth - 1) for c in moves)
        self._memo[key] = v
        return v

    def _opp_value(self, board: Board, depth: int) -> float:
        """Opponent to move."""
        if board.moves == SIZE:
            return 0.0
        key = (board.key(), depth)
        cached = self._memo.get(key)
        if cached is not None:
            return cached
        if depth == 0:
            v = -leaf_value(board)
        else:
            v = 0.0
            for c, p in self.model(board).items():
                if p <= 0.0:
                    continue
                if board.is_winning_move(c):
                    v -= p * win_value(board.moves + 1)
                else:
                    v += p * self._agent_value(board.play(c), depth - 1)
        self._memo[key] = v
        return v
