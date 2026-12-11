import itertools

import pytest

from c4.board import Board
from c4.opponents import TYPE_NAMES
from demo import (EXTRA, MENU, GameAborted, HumanOpponent, belief_bars, choose_opponent,
                  first_move_at, run_demo)


def capture():
    lines = []
    return lines, lambda s="": lines.append(str(s))


def uniform():
    return {n: 0.2 for n in TYPE_NAMES}


# ----------------------------------------------------------------- belief bars
def test_belief_bars_has_a_line_per_type_with_percentages():
    post = {"random": 0.1, "blocker": 0.2, "greedy": 0.3, "ab2": 0.15, "ab4": 0.25}
    text = belief_bars(post)
    lines = text.splitlines()
    assert len(lines) == 5
    for line, name in zip(lines, TYPE_NAMES):
        assert name in line and f"{post[name]:.1%}" in line


def test_belief_bar_length_is_proportional():
    post = {"random": 1.0, "blocker": 0.0, "greedy": 0.0, "ab2": 0.0, "ab4": 0.0}
    lines = belief_bars(post, width=20).splitlines()
    assert lines[0].count("#") == 20 and lines[1].count("#") == 0


def test_true_type_is_marked_only_when_given():
    assert belief_bars(uniform(), "ab2").count("true type") == 1
    assert "true type" in belief_bars(uniform(), "ab2").splitlines()[3]
    assert "true type" not in belief_bars(uniform(), None)


def test_first_move_at_threshold():
    hist = [{"ab4": 0.3}, {"ab4": 0.95}, {"ab4": 0.99}]
    assert first_move_at(hist, "ab4") == 2
    assert first_move_at([{"ab4": 0.3}], "ab4") is None


# ------------------------------------------------------------------------ menu
def test_menu_accepts_numbers_and_names_and_retries():
    lines, out = capture()
    answers = iter(["", "9", "abc", "3"])
    assert choose_opponent(lambda _: next(answers), out) == MENU[2] == "greedy"
    assert sum("please enter" in l for l in lines) == 3
    assert choose_opponent(lambda _: "AB4", out) == "ab4"
    assert choose_opponent(lambda _: "switcher", out) == "switcher"  # hidden extras by name


def test_menu_lists_every_option():
    lines, out = capture()
    choose_opponent(lambda _: "1", out)
    text = "\n".join(lines)
    for name in MENU:
        assert name in text


# ----------------------------------------------------------------- human input
def test_human_opponent_validates_input():
    lines, out = capture()
    answers = iter(["x", "9", "-1", "", "4"])
    human = HumanOpponent(lambda _: next(answers), out)
    assert human.choose(Board(), None) == 4
    assert sum("not a playable" in l for l in lines) == 4


def test_human_cannot_pick_a_full_column():
    full = Board.from_moves([0, 0, 0, 0, 0, 0])
    lines, out = capture()
    answers = iter(["0", "1"])
    assert HumanOpponent(lambda _: next(answers), out).choose(full, None) == 1
    assert any("not a playable" in l for l in lines)


def test_human_can_quit():
    with pytest.raises(GameAborted):
        HumanOpponent(lambda _: "q", print).choose(Board(), None)


# ------------------------------------------------------------------- full demo
def test_demo_plays_a_full_game_against_each_type():
    for name in TYPE_NAMES:
        lines, out = capture()
        res = run_demo(name, depth=2, seed=1, out=out)
        assert res["outcome"] in (-1, 0, 1) and res["true_type"] == name
        text = "\n".join(lines)
        assert "Agent's final top guess" in text and f"true type: {name}" in text
        # one belief display per opponent move, and the posterior is a distribution
        assert text.count("Agent's belief after") == len(res["history"]) > 0
        assert sum(res["final_belief"].values()) == pytest.approx(1.0)


def test_demo_is_reproducible_with_a_seed():
    a, out_a = capture()
    b, out_b = capture()
    run_demo("greedy", depth=2, seed=7, out=out_a)
    run_demo("greedy", depth=2, seed=7, out=out_b)
    assert a == b


def test_hide_truth_removes_marker_but_reveals_at_the_end():
    lines, out = capture()
    run_demo("blocker", depth=2, seed=2, hide_truth=True, out=out)
    text = "\n".join(lines)
    assert "<- true type" not in text
    assert "true type: blocker" in text  # revealed in the final summary


def test_marker_is_shown_by_default():
    lines, out = capture()
    run_demo("blocker", depth=2, seed=2, out=out)
    assert "<- true type" in "\n".join(lines)


def test_agent_can_play_second():
    lines, out = capture()
    res = run_demo("random", first="opponent", depth=2, seed=3, out=out)
    text = "\n".join(lines)
    assert "Agent (O) vs random (X)" in text
    assert text.index("Opponent (X) plays") < text.index("Agent (O) plays")
    assert res["outcome"] in (-1, 0, 1)


def test_step_waits_after_every_opponent_move():
    prompts = []
    lines, out = capture()
    res = run_demo("random", depth=2, seed=4, step=True, out=out,
                   input_fn=lambda p: prompts.append(p) or "")
    assert len(prompts) == len(res["history"])


def test_delay_sleeps_after_every_move():
    sleeps = []
    lines, out = capture()
    res = run_demo("random", depth=2, seed=4, delay=0.5, out=out, sleep=sleeps.append)
    assert len(sleeps) == len(res["moves"]) and set(sleeps) == {0.5}


def test_outside_opponent_has_no_true_type_in_the_five():
    lines, out = capture()
    res = run_demo("switcher", depth=2, seed=1, out=out)
    text = "\n".join(lines)
    assert res["true_type"] is None and "true type:" not in text and "<- true type" not in text


def test_human_game_runs_to_the_end_and_never_reveals_a_type():
    lines, out = capture()
    cycle = itertools.cycle("0123456")
    res = run_demo("human", depth=2, seed=1, out=out, input_fn=lambda _: next(cycle))
    assert res["true_type"] is None and res["outcome"] in (-1, 0, 1)
    assert "<- true type" not in "\n".join(lines)


def test_quitting_returns_none_and_says_so():
    lines, out = capture()
    assert run_demo("human", depth=2, seed=1, out=out, input_fn=lambda _: "q") is None
    assert "Game aborted." in "\n".join(lines)


def test_end_of_input_is_treated_as_quitting():
    def eof(_):
        raise EOFError

    lines, out = capture()
    assert run_demo("human", depth=2, seed=1, out=out, input_fn=eof) is None


def test_extra_opponents_are_available_by_name():
    assert set(EXTRA) == {"ab3", "centre", "switcher"}
