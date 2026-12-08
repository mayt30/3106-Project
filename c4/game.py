"""Play a game between two players.

Players need only ``choose(board, rng)``.  If a player also defines ``reset()``
it is called at the start of the game, and if it defines ``observe(board_before,
col)`` it is told about every move the *other* player makes (this is how the
adaptive agent watches its opponent).
"""
from __future__ import annotations

import random
from typing import Callable, List, Optional, Tuple

from .board import Board

# Callback: (player_index, board_before, column, board_after); player 0 moved first.
MoveCallback = Callable[[int, Board, int, Board], None]


def play_game(
    first,
    second,
    rng: Optional[random.Random] = None,
    on_move: Optional[MoveCallback] = None,
) -> Tuple[int, List[int]]:
    """Play one game.  Returns (result, moves): result is +1 if `first` won,
    -1 if `second` won and 0 for a draw; moves is the list of columns played."""
    rng = rng or random.Random()
    players = (first, second)
    for p in players:
        if hasattr(p, "reset"):
            p.reset()
    board = Board()
    moves: List[int] = []
    while not board.is_full():
        mover = board.player_to_move()
        col = players[mover].choose(board, rng)
        if not board.can_play(col):
            raise ValueError(f"{players[mover]!r} chose illegal column {col}")
        after = board.play(col)
        moves.append(col)
        watcher = players[1 - mover]
        if hasattr(watcher, "observe"):
            watcher.observe(board, col)
        if on_move is not None:
            on_move(mover, board, col, after)
        if after.last_mover_won():
            return (1 if mover == 0 else -1), moves
        board = after
    return 0, moves
