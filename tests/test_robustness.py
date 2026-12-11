import math
import random

import pytest

from c4 import metrics
from c4.board import Board
from c4.opponents import (TYPE_NAMES, CentreBiasedPolicy, NoisyOpponent, SwitchPolicy,
                          make_outside_policies, make_policies)
from experiments.robustness import mean_belief, play_cell


def play(cols):
    b = Board()
    for c in cols:
        b = b.play(c)
    return b


def fake(opp, beliefs):
    return {"opp": opp, "outcome": 1, "length": 20, "beliefs": beliefs, "kl": []}


def belief(**kw):
    """Belief vector in TYPE_NAMES order from keyword weights (rest 0)."""
    v = [kw.get(n, 0.0) for n in TYPE_NAMES]
    z = sum(v)
    return [x / z for x in v]


# ------------------------------------------------------------ outside policies
def test_outside_policies_are_not_among_the_five():
    outside = make_outside_policies(make_policies())
    assert set(outside) == {"ab3", "centre", "switcher"}
    assert not set(outside) & set(TYPE_NAMES)


def test_outside_policies_return_valid_distributions():
    outside = make_outside_policies(make_policies())
    for pol in outside.values():
        for b in (Board(), play([3, 3, 4]), play([0, 0, 0, 0, 0, 0])):
            d = pol.dist(b)
            assert math.isclose(sum(d.values()), 1.0)
            assert set(d) <= set(b.legal_moves())


def test_centre_bias_prefers_the_centre():
    d = CentreBiasedPolicy().dist(Board())
    assert d[3] > d[2] and d[3] > d[4]
    assert d[2] == pytest.approx(d[4]) and d[0] == pytest.approx(d[6])
    assert d[2] > d[1] > d[0]


def test_centre_bias_ignores_tactics():
    b = play([0, 3, 0, 3, 0])  # X has three stacked in column 0; O must block there
    assert b.threatened_columns() == [0]
    d = CentreBiasedPolicy().dist(b)
    assert d[0] < d[3]  # the tactical block is not preferred


def _quiet_position(n_stones):
    """A deterministic non-terminal position with `n_stones` stones."""
    rng = random.Random(0)
    while True:
        b = Board()
        while b.moves < n_stones and not b.last_mover_won():
            b = b.play(rng.choice(b.legal_moves()))
        if b.moves == n_stones and not b.last_mover_won():
            return b


def test_switcher_changes_behaviour_at_the_switch_point():
    pols = make_policies()
    sw = make_outside_policies(pols)["switcher"]
    early = play([0, 6])  # few stones: acts like random (uniform)
    assert all(p == pytest.approx(1 / 7) for p in sw.dist(early).values())
    late = _quiet_position(13)  # past the switch point: matches ab4 exactly
    assert sw.dist(late) == pols["ab4"].dist(late)


def test_switch_policy_name_describes_the_switch():
    pols = make_policies()
    sw = SwitchPolicy(pols["random"], pols["ab4"], 12)
    assert sw.name == "random->ab4@12"


def test_outside_policies_share_caches_with_the_five():
    pols = make_policies()
    sw = make_outside_policies(pols)["switcher"]
    assert sw.late is pols["ab4"]


# -------------------------------------------------------------- pairwise metrics
def test_pairwise_accuracy_compares_only_the_two_types():
    rs = [fake("ab4", [belief(ab4=0.5, ab2=0.4, random=0.1)]),   # ab4 above ab2
          fake("ab4", [belief(ab4=0.3, ab2=0.6, random=0.1)]),   # ab2 above ab4
          fake("ab4", [belief(ab4=0.1, ab2=0.1, random=0.8)])]   # random on top, but ab4 vs ab2 tied
    acc, n = metrics.pairwise_accuracy_at(rs, "ab4", "ab2", 1)
    assert n == 3 and acc == pytest.approx((1 + 0 + 0.5) / 3)


def test_pairwise_accuracy_ignores_other_true_types_and_short_games():
    rs = [fake("ab4", [belief(ab4=0.9, ab2=0.1)]), fake("random", [belief(random=1.0)])]
    assert metrics.pairwise_accuracy_at(rs, "ab4", "ab2", 1) == (1.0, 1)
    acc, n = metrics.pairwise_accuracy_at(rs, "ab4", "ab2", 2)
    assert n == 0 and math.isnan(acc)


def test_pairwise_moves_to_threshold():
    rs = [fake("ab4", [belief(ab4=0.5, ab2=0.5), belief(ab4=0.95, ab2=0.05)]),
          fake("ab4", [belief(ab4=0.5, ab2=0.5)]),
          fake("random", [belief(random=1.0)])]
    assert metrics.pairwise_moves_to_threshold(rs, "ab4", "ab2", 0.9) == [2, None]


def test_pairwise_threshold_is_two_way_not_absolute():
    # absolute P(ab4) is only 0.18, but two-way it is 0.9
    rs = [fake("ab4", [belief(ab4=0.18, ab2=0.02, random=0.8)])]
    assert metrics.pairwise_moves_to_threshold(rs, "ab4", "ab2", 0.9) == [1]


# ---------------------------------------------------------------- experiment helpers
def test_play_cell_is_reproducible_and_records_beliefs():
    pols = {**make_policies(), **make_outside_policies(make_policies())}
    a = play_cell("adaptive", "ab3", 2, pols, 2, 0.1, 0.1, 0)
    b = play_cell("adaptive", "ab3", 2, pols, 2, 0.1, 0.1, 0)
    assert a == b and len(a) == 2
    assert all(r["beliefs"] and all(abs(sum(x) - 1) < 1e-9 for x in r["beliefs"]) for r in a)


def test_play_cell_supports_a_random_player_and_outside_opponents():
    pols = {**make_policies(), **make_outside_policies(make_policies())}
    for opp in ("centre", "switcher"):
        res = play_cell("random", opp, 2, pols, 2, 0.1, 0.1, 1)
        assert len(res) == 2 and all(r["opp"] == opp for r in res)


def test_mean_belief_averages_over_games():
    rs = [fake("ab4", [belief(ab4=1.0), belief(ab4=1.0)]), fake("ab4", [belief(ab2=1.0)])]
    assert mean_belief(rs, 1) == pytest.approx(belief(ab4=0.5, ab2=0.5))
    assert mean_belief(rs, 2) == belief(ab4=1.0)  # only the first game lasted two moves
    assert mean_belief(rs, None) == pytest.approx(belief(ab4=0.5, ab2=0.5))
    assert mean_belief([], 1) is None
