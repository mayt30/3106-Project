import math
import random

import pytest

from c4.board import Board
from c4.heuristics import greedy_score
from c4.opponents import TYPE_NAMES, NoisyOpponent, make_policies


def play(cols):
    b = Board()
    for c in cols:
        b = b.play(c)
    return b


WIN_IN_ONE = play([0, 6, 1, 6, 2, 5])  # X to move, wins at column 3
MUST_BLOCK = play([0, 6, 1, 6, 2])  # O to move, must block column 3
BOARDS = [Board(), play([3, 3, 4]), MUST_BLOCK, WIN_IN_ONE]


@pytest.fixture(scope="module")
def policies():
    return make_policies()


def test_there_are_five_types(policies):
    assert set(policies) == set(TYPE_NAMES) and len(TYPE_NAMES) == 5


def test_policies_return_valid_distributions(policies):
    for name in TYPE_NAMES:
        for b in BOARDS:
            d = policies[name].dist(b)
            assert math.isclose(sum(d.values()), 1.0)
            assert set(d) <= set(b.legal_moves())
            assert all(p > 0 for p in d.values())


def test_policy_cache_returns_same_object(policies):
    assert policies["ab4"].dist(MUST_BLOCK) is policies["ab4"].dist(MUST_BLOCK)


def test_random_is_uniform(policies):
    d = policies["random"].dist(play([0, 0, 0, 0, 0, 0]))  # column 0 is full
    assert set(d) == {1, 2, 3, 4, 5, 6}
    assert all(p == pytest.approx(1 / 6) for p in d.values())


def test_blocker_wins_then_blocks_then_random(policies):
    pol = policies["blocker"]
    assert pol.dist(WIN_IN_ONE) == {3: 1.0}
    assert pol.dist(MUST_BLOCK) == {3: 1.0}
    assert pol.dist(Board()) == {c: pytest.approx(1 / 7) for c in range(7)}


def test_blocker_prefers_winning_over_blocking(policies):
    # X (to move) can win at col 3 AND O threatens col 6: it should win
    b = play([0, 6, 1, 6, 2, 6, 5, 4])  # X: 0,1,2,5   O: 6,6,6,4 -> O threatens col 6 vertically
    assert 3 in b.winning_columns() and 6 in b.threatened_columns()
    assert policies["blocker"].dist(b) == {c: pytest.approx(1 / len(b.winning_columns())) for c in b.winning_columns()}


@pytest.mark.parametrize("name", ["greedy", "ab2", "ab4"])
def test_lookahead_types_take_immediate_win(policies, name):
    assert policies[name].dist(WIN_IN_ONE) == {3: 1.0}


@pytest.mark.parametrize("name", ["ab2", "ab4"])
def test_alphabeta_types_block(policies, name):
    assert policies[name].dist(MUST_BLOCK) == {3: 1.0}


def test_greedy_picks_the_best_scoring_move(policies):
    b = play([3, 2, 4])
    best = max(greedy_score(b.play(c)) for c in b.legal_moves())
    for c in policies["greedy"].dist(b):
        assert greedy_score(b.play(c)) == best


def test_types_are_behaviourally_distinct(policies):
    """No two types give the same distribution on every test board."""
    for i, a in enumerate(TYPE_NAMES):
        for b in TYPE_NAMES[i + 1:]:
            assert any(policies[a].dist(x) != policies[b].dist(x) for x in BOARDS + [play([3, 3, 3, 4, 4])]), (a, b)


# ------------------------------------------------------------------ noise
def test_noise_gives_every_legal_move_positive_probability(policies):
    opp = NoisyOpponent(policies["ab4"], eps=0.1)
    probs = opp.move_probs(MUST_BLOCK)
    assert set(probs) == set(MUST_BLOCK.legal_moves())
    assert all(p > 0 for p in probs.values())
    assert math.isclose(sum(probs.values()), 1.0)


def test_noise_formula(policies):
    opp = NoisyOpponent(policies["blocker"], eps=0.2)
    probs = opp.move_probs(MUST_BLOCK)
    assert probs[3] == pytest.approx(0.2 / 7 + 0.8)
    assert probs[0] == pytest.approx(0.2 / 7)


def test_zero_noise_is_the_pure_policy(policies):
    opp = NoisyOpponent(policies["blocker"], eps=0.0)
    assert opp.move_probs(MUST_BLOCK)[3] == pytest.approx(1.0)


def test_full_noise_is_uniform(policies):
    opp = NoisyOpponent(policies["ab4"], eps=1.0)
    assert all(p == pytest.approx(1 / 7) for p in opp.move_probs(MUST_BLOCK).values())


def test_invalid_eps_rejected(policies):
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError):
            NoisyOpponent(policies["random"], eps=bad)


def test_choose_follows_move_probs(policies):
    opp = NoisyOpponent(policies["blocker"], eps=0.2)
    rng = random.Random(0)
    n = 4000
    hits = sum(opp.choose(MUST_BLOCK, rng) == 3 for _ in range(n))
    assert abs(hits / n - opp.move_probs(MUST_BLOCK)[3]) < 0.03


def test_choose_is_always_legal(policies):
    full_col0 = play([0, 0, 0, 0, 0, 0])
    rng = random.Random(1)
    for name in TYPE_NAMES:
        opp = NoisyOpponent(policies[name], eps=0.3)
        assert all(opp.choose(full_col0, rng) in full_col0.legal_moves() for _ in range(50))
