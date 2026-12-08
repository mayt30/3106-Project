import pytest

from c4.board import Board
from c4.opponents import NoisyOpponent, make_policies
from c4.search import Expectimax, leaf_value, win_value

POLICIES = make_policies()


def play(cols):
    b = Board()
    for c in cols:
        b = b.play(c)
    return b


WIN_IN_ONE = play([0, 6, 1, 6, 2, 5])  # X to move, wins at column 3
MUST_BLOCK = play([0, 6, 1, 6, 2])  # O to move, must block column 3
QUIET = play([3, 3])  # nothing tactical within two plies


def uniform_model(board):
    legal = board.legal_moves()
    return {c: 1 / len(legal) for c in legal}


def test_depth_must_be_positive():
    with pytest.raises(ValueError):
        Expectimax(0, uniform_model)


def test_takes_immediate_win_whatever_the_model():
    for name in ("random", "ab4"):
        model = NoisyOpponent(POLICIES[name], 0.1)
        col, value = Expectimax(3, model.move_probs).best_move(WIN_IN_ONE)
        assert col == 3 and value == pytest.approx(win_value(WIN_IN_ONE.moves + 1))


def test_blocks_against_a_competent_model():
    model = NoisyOpponent(POLICIES["ab4"], 0.1)
    assert Expectimax(3, model.move_probs).best_move(MUST_BLOCK)[0] == 3


def test_depth_one_value_is_minus_the_leaf_value_of_the_child():
    """With one ply the agent just evaluates the position it creates (opponent to move)."""
    values = Expectimax(1, uniform_model).move_values(QUIET)
    for c, v in values.items():
        assert v == pytest.approx(-leaf_value(QUIET.play(c)))


def test_depth_two_value_is_the_hand_computed_expectation():
    """value(c) = sum_m P(m) * leaf(board after c then m), with the agent to move at the leaf."""
    values = Expectimax(2, uniform_model).move_values(QUIET)
    for c in QUIET.legal_moves():
        child = QUIET.play(c)
        probs = uniform_model(child)
        expected = sum(p * leaf_value(child.play(m)) for m, p in probs.items())
        assert values[c] == pytest.approx(expected)


def test_point_mass_model_follows_a_single_reply():
    """If the opponent always answers in column 3, only that reply matters."""
    def always_3(board):
        return {3: 1.0} if board.can_play(3) else {board.legal_moves()[0]: 1.0}

    values = Expectimax(2, always_3).move_values(QUIET)
    for c in QUIET.legal_moves():
        child = QUIET.play(c)
        reply = 3 if child.can_play(3) else child.legal_moves()[0]
        assert values[c] == pytest.approx(leaf_value(child.play(reply)))


def test_zero_probability_moves_are_ignored():
    def only_col_0(board):
        return {0: 1.0, 1: 0.0, 2: 0.0}

    # would raise if a zero-probability branch were searched on an illegal move
    Expectimax(2, only_col_0).best_move(QUIET)


def test_ignoring_an_opponent_win_is_valued_as_a_loss():
    """X to move; O threatens to win at column 3.  Against an opponent that always
    wins when it can, every move except the block is worth exactly a loss."""
    board = play([6, 0, 6, 1, 5, 2])
    assert board.threatened_columns() == [3] and not board.winning_columns()
    model = NoisyOpponent(POLICIES["blocker"], 0.0)
    values = Expectimax(2, model.move_probs).move_values(board)
    loss = -win_value(board.moves + 2)  # O wins with its next stone
    for c, v in values.items():
        if c != 3:
            assert v == pytest.approx(loss)
    assert values[3] > loss
    assert Expectimax(2, model.move_probs).best_move(board)[0] == 3


def test_a_noisy_opponent_makes_ignoring_the_threat_only_probably_a_loss():
    """With eps = 0.5 the opponent misses the win some of the time, so the value of an
    ignored threat is strictly between a certain loss and the block."""
    board = play([6, 0, 6, 1, 5, 2])
    sure = Expectimax(2, NoisyOpponent(POLICIES["blocker"], 0.0).move_probs).move_values(board)[4]
    noisy = Expectimax(2, NoisyOpponent(POLICIES["blocker"], 0.5).move_probs).move_values(board)[4]
    assert noisy > sure


def test_best_move_is_deterministic_with_centre_tie_break():
    a = Expectimax(2, uniform_model).best_move(Board())
    b = Expectimax(2, uniform_model).best_move(Board())
    assert a == b and a[0] == 3  # symmetric position: the centre wins the tie
