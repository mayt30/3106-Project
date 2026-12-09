import pytest

from c4 import metrics
from c4.agents import AdaptiveAgent, KnownTypeAgent, MinimaxAgent
from c4.opponents import make_policies
from experiments.performance import make_agent, run_cell, summarise


def test_transfer_ratio():
    assert metrics.transfer_ratio(0.5, 0.9, 0.7, 0.03) == pytest.approx(0.5)
    assert metrics.transfer_ratio(0.5, 0.9, 0.9, 0.03) == pytest.approx(1.0)
    assert metrics.transfer_ratio(0.5, 0.9, 0.5, 0.03) == pytest.approx(0.0)
    assert metrics.transfer_ratio(0.5, 0.51, 0.7, 0.03) is None  # oracle gains nothing
    assert metrics.transfer_ratio(0.5, 0.4, 0.45, 0.03) == pytest.approx(0.5)  # works for worse oracles


def test_make_agent_kinds():
    pols = make_policies()
    assert isinstance(make_agent("minimax", "ab2", pols, 0.1, 2), MinimaxAgent)
    assert isinstance(make_agent("known", "ab2", pols, 0.1, 2), KnownTypeAgent)
    assert isinstance(make_agent("adaptive", "ab2", pols, 0.1, 2), AdaptiveAgent)
    with pytest.raises(ValueError):
        make_agent("oracle", "ab2", pols, 0.1, 2)


def test_known_agent_uses_the_opponents_model():
    pols = make_policies()
    agent = make_agent("known", "greedy", pols, 0.1, 2)
    assert agent.model.name == "greedy"


def test_run_cell_shape_and_reproducibility():
    pols = make_policies()
    a = run_cell("adaptive", "blocker", 4, pols, 2, 0.1, 0.1, 0)
    b = run_cell("adaptive", "blocker", 4, make_policies(), 2, 0.1, 0.1, 0)
    assert len(a) == 4 and a == b
    assert [r["agent_first"] for r in a] == [True, False, True, False]
    s = summarise(a)
    assert s["w"] + s["d"] + s["l"] == 4 and 0 <= s["score"] <= 1


def test_agents_all_beat_random_quickly():
    pols = make_policies()
    for kind in ("minimax", "known", "adaptive"):
        res = run_cell(kind, "random", 4, pols, 3, 0.1, 0.1, 0)
        assert metrics.wdl(res)[0] == 4, kind
