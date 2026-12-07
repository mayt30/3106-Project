"""Position evaluation heuristics.

The evaluation looks at the 69 "windows" (every set of four consecutive cells in
a line) on the board.  A window that holds stones of only one player is worth
more the more stones it holds, and stones in the centre column get a bonus.
"""
from __future__ import annotations

from .board import COLUMN, H1, HEIGHT, WIDTH, Board

CENTRE_COL = WIDTH // 2

# Value of a window that contains k of one player's stones and none of the other's.
WINDOW_WEIGHT = (0, 0, 2, 10)  # index = k in {0, 1, 2, 3}
CENTRE_WEIGHT = 3  # per stone in the centre column


def _build_windows():
    windows = []
    for c in range(WIDTH):
        for r in range(HEIGHT):
            for dc, dr in ((1, 0), (0, 1), (1, 1), (1, -1)):
                cells = [(c + i * dc, r + i * dr) for i in range(4)]
                if all(0 <= cc < WIDTH and 0 <= rr < HEIGHT for cc, rr in cells):
                    windows.append(sum(1 << (cc * H1 + rr) for cc, rr in cells))
    return tuple(windows)


WINDOWS = _build_windows()  # 69 windows on a 7x6 board
CENTRE_MASK = COLUMN[CENTRE_COL]


def heuristic(board: Board) -> int:
    """Static evaluation from the point of view of the player to move."""
    me = board.position
    other = board.mask ^ board.position
    score = CENTRE_WEIGHT * ((me & CENTRE_MASK).bit_count() - (other & CENTRE_MASK).bit_count())
    for w in WINDOWS:
        a = (me & w).bit_count()
        b = (other & w).bit_count()
        if b == 0:
            score += WINDOW_WEIGHT[a] if a < 4 else 0
        elif a == 0:
            score -= WINDOW_WEIGHT[b] if b < 4 else 0
    return score
