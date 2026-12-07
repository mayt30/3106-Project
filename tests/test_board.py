import pytest

from c4.board import WIDTH, Board, has_four
from c4.heuristics import WINDOWS, heuristic


def play(cols):
    b = Board()
    for c in cols:
        b = b.play(c)
    return b


def test_empty_board():
    b = Board()
    assert b.legal_moves() == list(range(WIDTH))
    assert b.moves == 0 and not b.is_full()


def test_play_alternates_players():
    rows = play([3, 0]).grid()
    assert rows[-1][3] == "X" and rows[-1][0] == "O"


def test_vertical_win():
    assert play([0, 1, 0, 1, 0, 1, 0]).last_mover_won()


def test_horizontal_win():
    assert play([0, 0, 1, 1, 2, 2, 3]).last_mover_won()


def test_diagonal_win():
    # X ends up on (0,0) (1,1) (2,2) (3,3)
    b = play([0, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3])
    assert b.last_mover_won()


def test_anti_diagonal_win():
    # X ends up on (3,0) (2,1) (1,2) (0,3)
    b = play([3, 2, 2, 1, 1, 0, 1, 0, 0, 6, 0])
    assert b.last_mover_won()


def test_no_win_before_four():
    assert not play([0, 0, 1, 1, 2, 2]).last_mover_won()


def test_no_wrap_between_columns():
    # bits 3,4,5 (top of column 0) plus bit 7 (bottom of column 1) must not form a line:
    # bit 6 is the sentinel separating the columns
    assert not has_four(0b10111000)
    assert has_four(0b1111000)  # four stacked in column 0 does win


def test_full_column_rejected():
    b = play([0, 0, 0, 0, 0, 0])
    assert 0 not in b.legal_moves()
    with pytest.raises(ValueError):
        b.play(0)


def test_winning_and_threatened_columns():
    b = play([0, 6, 1, 6, 2])  # X threatens column 3 on the bottom row; O to move
    assert b.threatened_columns() == [3]
    assert b.play(3).last_mover_won() is False  # O playing 3 blocks, no win
    assert play([0, 6, 1, 6, 2, 5]).winning_columns() == [3]  # X to move wins at 3


def test_key_distinguishes_positions():
    assert play([0, 1, 2, 3]).key() == play([0, 1, 2, 3]).key()
    assert play([0, 1]).key() != play([1, 0]).key()
    # transposition: same stones for each player -> same key
    assert play([0, 1, 2, 3]).key() == play([2, 3, 0, 1]).key()


def test_window_count():
    assert len(WINDOWS) == 69


def test_heuristic_prefers_centre():
    b = play([3])  # X took centre, O to move -> bad for the mover
    assert heuristic(b) < 0
    assert heuristic(play([3, 0])) > heuristic(play([0, 3]))  # X(centre) vs X(edge), X to move
