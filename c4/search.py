"""Depth-limited alpha-beta search (negamax form).

Values are utilities in [-1, 1] from the point of view of the player to move:

* a win after `n` stones are on the board is worth ``1 - 0.001 * n`` (so faster
  wins are better, and slower losses are better),
* a draw is 0,
* a non-terminal leaf is ``0.9 * tanh(heuristic / HEURISTIC_SCALE)``, which stays
  strictly inside the range of any terminal value.

Bounding the heuristic now keeps the later expectimax search (which averages
values) well behaved, and lets every agent share the same utilities.
"""
from __future__ import annotations

import math
from typing import Dict

from .board import SIZE, Board
from .heuristics import heuristic

HEURISTIC_SCALE = 30.0
LEAF_LIMIT = 0.9
INF = float("inf")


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
