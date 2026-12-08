import random

import pytest

from c4.agents import MinimaxAgent, RandomAgent
from c4.board import SIZE, Board
from c4.game import play_game
from c4.search import alphabeta_best_move, negamax, root_scores, win_value


def play(cols):
    b = Board()
    for c in cols:
        b = b.play(c)
    return b


WIN_IN_ONE = play([0, 6, 1, 6, 2, 5])  # X to move, wins at column 3
MUST_BLOCK = play([0, 6, 1, 6, 2])  # O to move, must block column 3


def test_takes_immediate_win():
    assert alphabeta_best_move(WIN_IN_ONE, 3) == 3


def test_blocks_immediate_loss():
    assert alphabeta_best_move(MUST_BLOCK, 3) == 3


def test_negamax_sees_the_loss_after_not_blocking():
    after_bad_move = MUST_BLOCK.play(0)  # O ignored the threat, X to move
    assert negamax(after_bad_move, 2, -2, 2) == pytest.approx(win_value(after_bad_move.moves + 1))


def test_root_scores_prefer_the_block():
    scores = root_scores(MUST_BLOCK, 3)
    assert max(scores, key=scores.get) == 3
    assert scores[3] > scores[0]


def test_pruning_does_not_change_the_value():
    """Alpha-beta must return the same best value as a full-window search."""
    board = play([3, 3, 4, 2, 4])
    for depth in (1, 2, 3):
        full = max(root_scores(board, depth).values())
        assert negamax(board, depth, -2, 2) == pytest.approx(full)


def test_fast_wins_are_preferred():
    assert win_value(9) > win_value(15)


def test_depth_must_be_positive():
    with pytest.raises(ValueError):
        MinimaxAgent(0)


def test_game_loop_alternates_and_ends():
    result, moves = play_game(RandomAgent(), RandomAgent(), random.Random(0))
    assert result in (-1, 0, 1)
    assert 7 <= len(moves) <= SIZE
    board = Board.from_moves(moves)
    assert board.last_mover_won() == (result != 0)


def test_game_loop_rejects_illegal_move():
    class Bad:
        def choose(self, board, rng):
            return 99

    with pytest.raises(ValueError):
        play_game(Bad(), RandomAgent(), random.Random(0))


@pytest.mark.parametrize("agent_first", [True, False])
def test_minimax_beats_random(agent_first):
    wins = 0
    for seed in range(10):
        rng = random.Random(seed)
        agent, rand = MinimaxAgent(3), RandomAgent()
        first, second = (agent, rand) if agent_first else (rand, agent)
        result, _ = play_game(first, second, rng)
        wins += (result == 1) if agent_first else (result == -1)
    assert wins == 10
