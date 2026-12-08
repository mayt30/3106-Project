import math
import random

import pytest

from c4.belief import BeliefTracker
from c4.board import Board
from c4.opponents import TYPE_NAMES, NoisyOpponent, make_policies

POLICIES = make_policies()


def models(eps=0.1):
    return {n: NoisyOpponent(POLICIES[n], eps) for n in TYPE_NAMES}


def play(cols):
    b = Board()
    for c in cols:
        b = b.play(c)
    return b


MUST_BLOCK = play([0, 6, 1, 6, 2])  # O to move; column 3 blocks


def test_prior_is_uniform_and_normalised():
    post = BeliefTracker(models()).posterior
    assert all(p == pytest.approx(0.2) for p in post.values())


def test_custom_prior_is_normalised():
    bt = BeliefTracker(models(), prior={"random": 3, "blocker": 1, "greedy": 1, "ab2": 1, "ab4": 0})
    assert sum(bt.posterior.values()) == pytest.approx(1.0)
    assert bt.posterior["random"] == pytest.approx(0.5)
    assert bt.posterior["ab4"] == pytest.approx(0.0)


def test_invalid_priors_rejected():
    with pytest.raises(ValueError):
        BeliefTracker(models(), prior={n: -1.0 if n == "random" else 1.0 for n in TYPE_NAMES})
    with pytest.raises(ValueError):
        BeliefTracker(models(), prior={n: 0.0 for n in TYPE_NAMES})


def test_zero_prior_type_stays_ruled_out():
    bt = BeliefTracker(models(), prior={"random": 1, "blocker": 1, "greedy": 1, "ab2": 1, "ab4": 0})
    bt.update(MUST_BLOCK, 3)
    assert bt.posterior["ab4"] == 0.0
    assert sum(bt.posterior.values()) == pytest.approx(1.0)


def test_update_matches_hand_computed_bayes():
    ms = models()
    bt = BeliefTracker(ms)
    bt.update(MUST_BLOCK, 3)
    lik = {n: ms[n].move_prob(MUST_BLOCK, 3) for n in TYPE_NAMES}
    z = sum(lik.values())
    for n in TYPE_NAMES:
        assert bt.posterior[n] == pytest.approx(lik[n] / z)


def test_blocking_is_evidence_against_random():
    bt = BeliefTracker(models())
    bt.update(MUST_BLOCK, 3)
    assert bt.posterior["random"] < 0.2 < bt.posterior["blocker"]


def test_ignoring_a_threat_is_evidence_against_blockers():
    bt = BeliefTracker(models())
    bt.update(MUST_BLOCK, 0)  # a move that does not block
    post = bt.posterior
    assert post["random"] > post["blocker"] and post["random"] > post["ab4"]


def test_posterior_stays_normalised_after_many_updates():
    bt = BeliefTracker(models())
    rng = random.Random(0)
    board = Board()
    while not board.is_full():
        col = rng.choice(board.legal_moves())
        bt.update(board, col)
        board = board.play(col)
        assert sum(bt.posterior.values()) == pytest.approx(1.0)
        if board.last_mover_won():
            break


def test_update_order_does_not_matter_for_fixed_evidence():
    evidence = [(play([3]), 3), (play([3, 3]), 2), (play([3, 3, 4]), 4)]
    a, b = BeliefTracker(models()), BeliefTracker(models())
    for ev in evidence:
        a.update(*ev)
    for ev in reversed(evidence):
        b.update(*ev)
    for n in TYPE_NAMES:
        assert a.posterior[n] == pytest.approx(b.posterior[n])


def test_reset_restores_the_prior_and_counter():
    bt = BeliefTracker(models())
    bt.update(MUST_BLOCK, 3)
    bt.reset()
    assert bt.n_updates == 0
    assert all(p == pytest.approx(0.2) for p in bt.posterior.values())


def test_n_updates_counts_observations():
    bt = BeliefTracker(models())
    bt.update(MUST_BLOCK, 3)
    bt.update(MUST_BLOCK, 3)
    assert bt.n_updates == 2


def test_top_returns_the_most_likely_type():
    bt = BeliefTracker(models())
    for _ in range(5):
        bt.update(MUST_BLOCK, 3)
    assert bt.top() in ("blocker", "ab2", "ab4")


def test_predict_is_the_posterior_weighted_mixture():
    ms = models()
    bt = BeliefTracker(ms)
    b = play([3, 3])
    mix = bt.predict(b)
    assert sum(mix.values()) == pytest.approx(1.0)
    assert mix[4] == pytest.approx(sum(0.2 * ms[n].move_prob(b, 4) for n in TYPE_NAMES))


def test_predict_accepts_a_fixed_posterior_snapshot():
    ms = models()
    bt = BeliefTracker(ms)
    b = play([3, 3])
    only_random = {n: (1.0 if n == "random" else 0.0) for n in TYPE_NAMES}
    mix = bt.predict(b, only_random)
    for c, p in ms["random"].move_probs(b).items():
        assert mix[c] == pytest.approx(p)


# ----------------------------------------- does the belief find the true type?
def simulate(true_name, n_moves, seed, eps=0.1):
    """Feed a tracker the moves of a real noisy opponent playing against a random player."""
    ms = models(eps)
    opp = ms[true_name]
    rng = random.Random(seed)
    bt = BeliefTracker(ms)
    board, seen = Board(), 0
    while seen < n_moves and not board.is_full():
        if board.player_to_move() == 1:  # the opponent moves second
            col = opp.choose(board, rng)
            bt.update(board, col)
            seen += 1
        else:
            col = rng.choice(board.legal_moves())
        board = board.play(col)
        if board.last_mover_won():
            break
    return bt


@pytest.mark.parametrize("true_name", ["random", "blocker", "greedy"])
def test_belief_concentrates_on_true_type(true_name):
    hits = sum(simulate(true_name, 25, seed).top() == true_name for seed in range(10))
    assert hits >= 8  # identification is statistical; most runs should succeed


def test_alphabeta_types_are_confusable_but_separated_from_the_rest():
    """ab4 and ab2 often choose the same move, so belief splits between them,
    but almost no mass should go to the clearly different types."""
    posts = [simulate("ab4", 25, seed).posterior for seed in range(10)]
    mean = {n: sum(p[n] for p in posts) / len(posts) for n in TYPE_NAMES}
    assert mean["ab4"] > 0.5
    assert mean["ab4"] + mean["ab2"] > 0.85
