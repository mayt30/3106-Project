import math

import pytest

from c4 import metrics
from c4.agents import MinimaxAgent
from c4.opponents import TYPE_NAMES, make_policies
from experiments.identification import kl_divergence, run_game


def fake(opp, beliefs, kl=None):
    return {"opp": opp, "outcome": 1, "length": 20, "beliefs": beliefs, "kl": kl or []}


def belief(true_name, p):
    idx = TYPE_NAMES.index(true_name)
    rest = (1 - p) / 4
    return [p if i == idx else rest for i in range(5)]


# ------------------------------------------------------------------ metrics
def test_accuracy_counts_only_games_that_last_long_enough():
    rs = [fake("ab4", [belief("ab4", 0.3), belief("ab4", 0.95)]),
          fake("ab4", [belief("ab4", 0.1)])]
    assert metrics.accuracy_at(rs, 1) == (0.5, 2)  # second game's top guess is wrong at N=1
    assert metrics.accuracy_at(rs, 2) == (1.0, 1)
    acc, n = metrics.accuracy_at(rs, 3)
    assert n == 0 and math.isnan(acc)


def test_tied_beliefs_share_credit():
    uniform = [0.2] * 5
    rs = [fake(name, [uniform]) for name in TYPE_NAMES]
    assert metrics.accuracy_at(rs, 1)[0] == pytest.approx(0.2)
    # not 100% for whichever type is listed first
    assert metrics.accuracy_at([rs[0]], 1)[0] == pytest.approx(0.2)
    assert metrics.accuracy_at([rs[4]], 1)[0] == pytest.approx(0.2)


def test_moves_to_threshold():
    rs = [fake("ab4", [belief("ab4", 0.3), belief("ab4", 0.95)]),
          fake("ab4", [belief("ab4", 0.1), belief("ab4", 0.15)])]
    assert metrics.moves_to_threshold(rs, 0.9) == [2, None]
    assert metrics.moves_to_threshold(rs, 0.2) == [1, None]


def test_mean_true_belief_curve():
    rs = [fake("ab4", [belief("ab4", 0.4), belief("ab4", 0.8)]),
          fake("ab4", [belief("ab4", 0.2)])]
    curve = metrics.mean_true_belief_curve(rs, 3)
    assert curve[0] == (pytest.approx(0.3), 2)
    assert curve[1] == (pytest.approx(0.8), 1)
    assert curve[2][1] == 0 and math.isnan(curve[2][0])


def test_confusion_matrix_rows_and_ties():
    rs = [fake("ab4", [belief("ab4", 0.9)]),
          fake("ab4", [belief("ab2", 0.9)]),
          fake("random", [[0.2] * 5])]
    cm = metrics.confusion_matrix(rs, 1)
    assert cm["ab4"]["ab4"] == 1 and cm["ab4"]["ab2"] == 1
    assert sum(cm["random"].values()) == pytest.approx(1.0)
    assert cm["random"]["random"] == pytest.approx(0.2)
    # n=None uses the final belief of each game
    rs2 = [fake("ab4", [belief("ab2", 0.9), belief("ab4", 0.9)])]
    assert metrics.confusion_matrix(rs2, None)["ab4"]["ab4"] == 1


def test_confusion_skips_games_too_short():
    cm = metrics.confusion_matrix([fake("ab4", [belief("ab4", 0.9)])], 3)
    assert sum(sum(row.values()) for row in cm.values()) == 0


def test_mean_kl():
    rs = [fake("ab4", [], kl=[[1, 2, 3, 4, 0], [3, 2, 1, 0, 0]])]
    kl = metrics.mean_kl(rs)
    assert kl["random"] == 2 and kl["ab2"] == 2 and kl["ab4"] == 0


def test_kl_divergence_basics():
    p = {0: 0.5, 1: 0.5}
    assert kl_divergence(p, p) == pytest.approx(0.0)
    assert kl_divergence(p, {0: 0.9, 1: 0.1}) > 0
    assert kl_divergence({0: 1.0, 1: 0.0}, {0: 0.5, 1: 0.5}) == pytest.approx(math.log(2))


# ----------------------------------------------------------------- experiment
def test_run_game_records_one_belief_per_opponent_move():
    pols = make_policies()
    for game in (0, 1):  # player first, then player second
        r = run_game(MinimaxAgent(2), pols, "blocker", game, 0.1, 0.1, 0)
        assert len(r["beliefs"]) == len(r["kl"])
        expected = r["length"] // 2 if game == 0 else (r["length"] + 1) // 2
        assert len(r["beliefs"]) == expected
        assert all(sum(b) == pytest.approx(1.0) for b in r["beliefs"])
        assert all(v >= -1e-12 for row in r["kl"] for v in row)


def test_run_game_is_reproducible():
    pols = make_policies()
    a = run_game(MinimaxAgent(2), pols, "ab2", 3, 0.1, 0.1, 5)
    b = run_game(MinimaxAgent(2), pols, "ab2", 3, 0.1, 0.1, 5)
    assert a == b


def test_kl_of_true_type_against_itself_is_zero_when_models_match():
    pols = make_policies()
    r = run_game(MinimaxAgent(2), pols, "greedy", 0, 0.1, 0.1, 1)
    greedy_col = TYPE_NAMES.index("greedy")
    assert all(row[greedy_col] == pytest.approx(0.0) for row in r["kl"])
