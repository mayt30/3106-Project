import pytest

from c4 import metrics
from c4.agents import MinimaxAgent
from c4.opponents import make_policies
from experiments.baseline import run_game


def _r(outcome, length=20):
    return {"outcome": outcome, "length": length}


def test_wdl_and_scores():
    rs = [_r(1), _r(1), _r(0), _r(-1)]
    assert metrics.wdl(rs) == (2, 1, 1)
    assert metrics.game_scores(rs) == [1.0, 1.0, 0.5, 0.0]


def test_mean_ci():
    mean, ci = metrics.mean_ci([1.0, 0.0, 1.0, 0.0])
    assert mean == pytest.approx(0.5) and ci > 0
    assert metrics.mean_ci([1.0, 1.0, 1.0]) == (1.0, 0.0)
    assert metrics.mean_ci([])[0] != metrics.mean_ci([])[0]  # nan


def test_mean_win_length_only_counts_wins():
    assert metrics.mean_win_length([_r(1, 10), _r(1, 20), _r(-1, 40)]) == 15
    assert metrics.mean_win_length([_r(-1)]) is None


def test_run_game_is_reproducible_and_well_formed():
    pols = make_policies()
    agent = MinimaxAgent(2)
    a = run_game(agent, pols["blocker"], "blocker", 3, 0.1, 7)
    b = run_game(agent, pols["blocker"], "blocker", 3, 0.1, 7)
    assert a == b
    assert a["outcome"] in (-1, 0, 1) and 7 <= a["length"] <= 42


def test_agent_moves_first_on_even_games_only():
    pols = make_policies()
    agent = MinimaxAgent(2)
    assert run_game(agent, pols["random"], "random", 0, 0.1, 0)["agent_first"]
    assert not run_game(agent, pols["random"], "random", 1, 0.1, 0)["agent_first"]


def test_outcome_is_from_the_agents_point_of_view():
    """Minimax crushes a random opponent from either seat."""
    pols = make_policies()
    agent = MinimaxAgent(3)
    for g in range(6):
        assert run_game(agent, pols["random"], "random", g, 0.1, 0)["outcome"] == 1
