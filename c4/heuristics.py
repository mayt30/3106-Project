"""Position evaluation heuristics.

Both evaluations look at the 69 "windows" (every set of four consecutive cells in
a line) on the board.

* `heuristic` is the full evaluation used at the leaves of the game-tree
  search.  It scores both players' open windows and the centre column.
* `greedy_score` is the deliberately simpler evaluation used by the Greedy
  opponent.  It only rewards the mover's own lines and never looks at the
  other player's threats, which is what makes the Greedy type exploitable.
"""
from __future__ import annotations

from .board import COLUMN, H1, HEIGHT, WIDTH, Board, has_four

CENTRE_COL = WIDTH // 2

# Value of a window that contains k of one player's stones and none of the other's.
WINDOW_WEIGHT = (0, 0, 2, 10)  # index = k in {0, 1, 2, 3}
CENTRE_WEIGHT = 3  # per stone in the centre column

GREEDY_WINDOW_WEIGHT = (0, 1, 4, 12)
GREEDY_CENTRE_WEIGHT = 2
GREEDY_WIN = 10_000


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


def greedy_score(board: Board) -> int:
    """Score of the position for the player who just moved (own lines only).

    Used by the Greedy opponent after it tentatively plays a column.
    """
    mine = board.mask ^ board.position  # the player who just moved
    other = board.position
    if has_four(mine):
        return GREEDY_WIN
    score = GREEDY_CENTRE_WEIGHT * (mine & CENTRE_MASK).bit_count()
    for w in WINDOWS:
        if (other & w) == 0:
            # a window holding all four stones would already have been a win
            score += GREEDY_WINDOW_WEIGHT[(mine & w).bit_count()]
    return score

