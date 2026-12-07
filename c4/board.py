"""Bitboard implementation of Connect 4 (7 columns x 6 rows).

Layout: each column uses HEIGHT + 1 bits (the extra top bit is a sentinel that
stops wins from wrapping between columns).  Bit index = col * (HEIGHT + 1) + row,
with row 0 at the bottom::

    .  .  .  .  .  .  .     <- sentinel row (always empty)
    5 12 19 26 33 40 47
    4 11 18 25 32 39 46
    3 10 17 24 31 38 45
    2  9 16 23 30 37 44
    1  8 15 22 29 36 43
    0  7 14 21 28 35 42

A `Board` stores the stones of the player to move (`position`) and of both
players together (`mask`).  Boards are immutable: `play` returns a new board.
The bitboard trick follows Pascal Pons' Connect 4 solver write-up.
"""
from __future__ import annotations

from typing import Iterable, List

WIDTH = 7
HEIGHT = 6
H1 = HEIGHT + 1
SIZE = WIDTH * HEIGHT

# Search/tie-break order: centre columns first (they take part in the most lines).
MOVE_ORDER = (3, 2, 4, 1, 5, 0, 6)


def _bottom_mask(col: int) -> int:
    return 1 << (col * H1)


def _top_mask(col: int) -> int:
    return 1 << (col * H1 + HEIGHT - 1)


def _column_mask(col: int) -> int:
    return ((1 << HEIGHT) - 1) << (col * H1)


BOTTOM = tuple(_bottom_mask(c) for c in range(WIDTH))
TOP = tuple(_top_mask(c) for c in range(WIDTH))
COLUMN = tuple(_column_mask(c) for c in range(WIDTH))


def has_four(stones: int) -> bool:
    """True if the bitboard `stones` contains four in a row in any direction."""
    m = stones & (stones >> H1)  # horizontal
    if m & (m >> (2 * H1)):
        return True
    m = stones & (stones >> (H1 - 1))  # diagonal \
    if m & (m >> (2 * (H1 - 1))):
        return True
    m = stones & (stones >> (H1 + 1))  # diagonal /
    if m & (m >> (2 * (H1 + 1))):
        return True
    m = stones & (stones >> 1)  # vertical
    return bool(m & (m >> 2))


class Board:
    """Immutable Connect 4 position."""

    __slots__ = ("position", "mask", "moves")

    def __init__(self, position: int = 0, mask: int = 0, moves: int = 0):
        self.position = position  # stones of the player to move
        self.mask = mask  # stones of both players
        self.moves = moves  # number of stones played so far

    # ------------------------------------------------------------------ queries
    def can_play(self, col: int) -> bool:
        return 0 <= col < WIDTH and (self.mask & TOP[col]) == 0

    def legal_moves(self) -> List[int]:
        """Playable columns in natural order 0..6."""
        return [c for c in range(WIDTH) if (self.mask & TOP[c]) == 0]

    def ordered_moves(self) -> List[int]:
        """Playable columns, centre first (good for alpha-beta pruning)."""
        return [c for c in MOVE_ORDER if (self.mask & TOP[c]) == 0]

    def is_full(self) -> bool:
        return self.moves == SIZE

    def player_to_move(self) -> int:
        """0 for the player who moved first, 1 for the other."""
        return self.moves & 1

    def current_stones(self) -> int:
        return self.position

    def opponent_stones(self) -> int:
        return self.mask ^ self.position

    def key(self) -> int:
        """Unique integer identifying the position (usable as a dict key)."""
        return self.position + self.mask

    # ------------------------------------------------------------------- moves
    def _new_stone(self, col: int) -> int:
        return (self.mask + BOTTOM[col]) & COLUMN[col]

    def is_winning_move(self, col: int) -> bool:
        """Would the player to move win immediately by playing `col`?"""
        return has_four(self.position | self._new_stone(col))

    def play(self, col: int) -> "Board":
        if not self.can_play(col):
            raise ValueError(f"column {col} is not playable")
        return Board(
            self.position ^ self.mask,
            self.mask | (self.mask + BOTTOM[col]),
            self.moves + 1,
        )

    def last_mover_won(self) -> bool:
        """True if the player who just moved has four in a row."""
        return has_four(self.mask ^ self.position)

    def winning_columns(self) -> List[int]:
        """Columns where the player to move wins immediately."""
        return [c for c in self.legal_moves() if self.is_winning_move(c)]

    def threatened_columns(self) -> List[int]:
        """Columns where the *other* player would win if they could move there."""
        other = self.opponent_stones()
        return [
            c for c in self.legal_moves() if has_four(other | self._new_stone(c))
        ]

    # ------------------------------------------------------------ construction
    @classmethod
    def from_moves(cls, moves: Iterable[int] | str) -> "Board":
        """Build a board from a sequence of columns (0-indexed), e.g. "3344"."""
        board = cls()
        for m in moves:
            board = board.play(int(m))
        return board

    # ----------------------------------------------------------------- display
    def grid(self) -> List[List[str]]:
        """Rows from top to bottom; 'X' = first player, 'O' = second, '.' = empty."""
        first = self.position if self.moves % 2 == 0 else self.mask ^ self.position
        rows = []
        for r in range(HEIGHT - 1, -1, -1):
            row = []
            for c in range(WIDTH):
                bit = 1 << (c * H1 + r)
                if first & bit:
                    row.append("X")
                elif self.mask & bit:
                    row.append("O")
                else:
                    row.append(".")
            rows.append(row)
        return rows

    def __str__(self) -> str:
        lines = [" ".join(row) for row in self.grid()]
        lines.append(" ".join(str(c) for c in range(WIDTH)))
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"Board(moves={self.moves}, key={self.key()})"
