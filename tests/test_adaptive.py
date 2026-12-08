import random

import pytest

from c4.agents import AdaptiveAgent, KnownTypeAgent, MinimaxAgent, RandomAgent
from c4.board import Board
from c4.game import play_game
from c4.opponents import TYPE_NAMES, NoisyOpponent, make_policies

POLICIES = make_policies()


def models(eps=0.1):
    return {n: NoisyOpponent(POLICIES[n], eps) for n in TYPE_NAMES}


def play(cols):
    b = Board()
    for c in cols:
        b = b.play(c)
    return b


WIN_IN_ONE = play([0, 6, 1, 6, 2, 5])
MUST_BLOCK = play([0, 6, 1, 6, 2])


class Recorder:
    """A player that records the hook calls it receives."""

    name = "recorder"

    def __init__(self, inner):
        self.inner, self.resets, self.seen = inner, 0, []

    def reset(self):
        self.resets += 1

    def observe(self, board_before, col):
        self.seen.append(col)

    def choose(self, board, rng):
        return self.inner.choose(board, rng)


# ------------------------------------------------------------------ game hooks
def test_game_loop_calls_reset_and_observe():
    a, b = Recorder(RandomAgent()), Recorder(RandomAgent())
    result, moves = play_game(a, b, random.Random(0))
    assert a.resets == b.resets == 1
    assert a.seen == moves[1::2]  # a moves first, so it sees the second player's moves
    assert b.seen == moves[0::2]


def test_players_without_hooks_still_work():
    result, moves = play_game(RandomAgent(), RandomAgent(), random.Random(1))
    assert len(moves) >= 7


# ---------------------------------------------------------------------- agents
@pytest.mark.parametrize("make", [
    lambda: KnownTypeAgent(NoisyOpponent(POLICIES["ab4"], 0.1), 3),
    lambda: AdaptiveAgent(models(), 3),
])
def test_agents_take_wins_and_block(make):
    agent = make()
    assert agent.choose(WIN_IN_ONE, random.Random(0)) == 3
    if hasattr(agent, "reset"):
        agent.reset()
    # uniform belief still sees that not blocking is risky
    assert agent.choose(MUST_BLOCK, random.Random(0)) == 3


def test_depth_validation():
    with pytest.raises(ValueError):
        KnownTypeAgent(NoisyOpponent(POLICIES["random"], 0.1), 0)
    with pytest.raises(ValueError):
        AdaptiveAgent(models(), 0)


def test_adaptive_updates_its_belief_from_observed_moves():
    agent = AdaptiveAgent(models(), 2)
    agent.observe(MUST_BLOCK, 3)  # the opponent blocked
    assert agent.belief.n_updates == 1
    post = agent.belief.posterior
    assert post["random"] < 0.2 < post["blocker"]


def test_adaptive_resets_between_games():
    agent = AdaptiveAgent(models(), 2)
    play_game(agent, NoisyOpponent(POLICIES["blocker"], 0.1), random.Random(2))
    assert agent.belief.n_updates > 0
    play_game(agent, NoisyOpponent(POLICIES["blocker"], 0.1), random.Random(3))
    # the second game started from a fresh prior, so the count is for one game only
    assert agent.belief.n_updates < 25


def test_belief_in_the_true_type_grows_during_a_game():
    agent = AdaptiveAgent(models(), 3)
    play_game(agent, NoisyOpponent(POLICIES["ab4"], 0.1), random.Random(4))
    post = agent.belief.posterior
    assert post["ab4"] + post["ab2"] > 0.5
    assert post["random"] < 0.05


def test_adaptive_with_a_certain_belief_chooses_like_the_known_agent():
    """If the prior puts all mass on one type, the adaptive agent IS the known-type agent."""
    rng = random.Random(0)
    boards = [Board(), play([3, 3]), play([3, 2, 4, 3]), MUST_BLOCK, WIN_IN_ONE, play([0, 1, 2, 3, 4, 5, 6])]
    for name in ("random", "blocker", "ab2"):
        known = KnownTypeAgent(NoisyOpponent(POLICIES[name], 0.1), 3)
        adaptive = AdaptiveAgent(models(), 3, prior={n: 1.0 if n == name else 0.0 for n in TYPE_NAMES})
        for b in boards:
            assert adaptive.choose(b, rng) == known.choose(b, rng), (name, str(b))


def test_adaptive_with_the_uniform_prior_has_a_legal_first_move():
    agent = AdaptiveAgent(models(), 3)
    assert agent.choose(Board(), random.Random(0)) in range(7)


def test_known_agent_beats_random_from_either_seat():
    opp = NoisyOpponent(POLICIES["random"], 0.1)
    for first in (True, False):
        agent = KnownTypeAgent(opp, 3)
        a, b = (agent, opp) if first else (opp, agent)
        result, _ = play_game(a, b, random.Random(5))
        assert result == (1 if first else -1)


def test_minimax_agent_is_unaffected_by_the_hooks():
    # MinimaxAgent defines neither reset nor observe
    assert not hasattr(MinimaxAgent(2), "observe")
    play_game(MinimaxAgent(2), RandomAgent(), random.Random(0))
