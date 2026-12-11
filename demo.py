#!/usr/bin/env python3
"""Command-line demo: watch the adaptive agent work out who it is playing, move by move.

    python demo.py                       # choose an opponent from a menu
    python demo.py --opponent ab4        # random | blocker | greedy | ab2 | ab4
    python demo.py --opponent human      # YOU are the opponent: see what the agent thinks of you
    python demo.py --opponent switcher   # an opponent the agent has no model for (also: ab3, centre)

Useful when presenting:
    --step         wait for Enter after every opponent move
    --delay 1.5    pause 1.5 seconds after every move
    --hide-truth   do not mark the true type in the belief bars (it is revealed at the end)
    --first opponent   let the opponent move first
    --seed 3       reproduce a game exactly

The agent plays the first player ("X") unless --first opponent.  After every
opponent move the agent updates its belief over the five opponent types:
random, blocker, greedy, ab2 and ab4.
"""
from __future__ import annotations

import argparse
import random
import time
from typing import Callable, Dict, List, Optional

from c4.agents import AdaptiveAgent
from c4.board import Board
from c4.game import play_game
from c4.opponents import TYPE_NAMES, NoisyOpponent, make_outside_policies, make_policies

DESCRIPTIONS = {
    "random": "plays uniformly random moves",
    "blocker": "wins or blocks when it can, otherwise random",
    "greedy": "one-move lookahead, only values its own lines",
    "ab2": "alpha-beta search, depth 2",
    "ab4": "alpha-beta search, depth 4",
    "ab3": "alpha-beta search, depth 3 (not one of the agent's five types)",
    "centre": "likes the centre, ignores tactics (not one of the five types)",
    "switcher": "random at first, then alpha-beta depth 4 (not one of the five types)",
    "human": "you (type a column 0-6, or q to quit)",
}
MENU = list(TYPE_NAMES) + ["human"]
EXTRA = ("ab3", "centre", "switcher")
BAR_WIDTH = 30


class GameAborted(Exception):
    """Raised when the player quits with 'q'."""


class HumanOpponent:
    """Asks the person at the keyboard for a column."""

    name = "human"

    def __init__(self, input_fn: Callable[[str], str] = input, out: Callable[[str], None] = print):
        self.input_fn, self.out = input_fn, out

    def choose(self, board: Board, rng: random.Random) -> int:
        while True:
            raw = self.input_fn("Your move (column 0-6, q to quit): ").strip().lower()
            if raw in ("q", "quit"):
                raise GameAborted
            if raw.isdigit() and board.can_play(int(raw)):
                return int(raw)
            self.out("  not a playable column, try again")


def belief_bars(posterior: Dict[str, float], true_type: Optional[str] = None, width: int = BAR_WIDTH) -> str:
    """One line per type: name, bar, percentage (and a marker on the true type)."""
    lines = []
    for name in TYPE_NAMES:
        p = posterior[name]
        bar = "#" * round(p * width)
        mark = "   <- true type" if name == true_type else ""
        lines.append(f"  {name:8s} |{bar:<{width}s}| {p:6.1%}{mark}")
    return "\n".join(lines)


def choose_opponent(input_fn: Callable[[str], str] = input, out: Callable[[str], None] = print) -> str:
    out("Choose an opponent:")
    for i, n in enumerate(MENU, 1):
        out(f"  {i}. {n:8s} {DESCRIPTIONS[n]}")
    while True:
        raw = input_fn("> ").strip().lower()
        if raw.isdigit() and 1 <= int(raw) <= len(MENU):
            return MENU[int(raw) - 1]
        if raw in MENU or raw in EXTRA:
            return raw
        out("  please enter a number or a name from the list")


def first_move_at(history: List[Dict[str, float]], name: str, threshold: float = 0.9) -> Optional[int]:
    """Number of opponent moves after which the belief in `name` first reached `threshold`."""
    return next((i + 1 for i, post in enumerate(history) if post[name] >= threshold), None)


def run_demo(
    opponent: str,
    first: str = "agent",
    depth: int = 3,
    eps: float = 0.1,
    seed: Optional[int] = None,
    delay: float = 0.0,
    hide_truth: bool = False,
    step: bool = False,
    out: Callable[[str], None] = print,
    input_fn: Callable[[str], str] = input,
    sleep: Callable[[float], None] = time.sleep,
) -> Optional[dict]:
    """Play one demo game.  Returns a summary dict, or None if the player quit."""
    five = make_policies()
    policies = {**five, **make_outside_policies(five)}
    human = opponent == "human"
    opp_player = HumanOpponent(input_fn, out) if human else NoisyOpponent(policies[opponent], eps)
    true_type = opponent if opponent in TYPE_NAMES else None  # only meaningful for the five types
    shown_truth = None if (hide_truth or human) else true_type

    models = {n: NoisyOpponent(policies[n], eps) for n in TYPE_NAMES}
    agent = AdaptiveAgent(models, depth=depth)
    agent_first = first == "agent"
    a_sym, o_sym = ("X", "O") if agent_first else ("O", "X")
    agent_index = 0 if agent_first else 1
    history: List[Dict[str, float]] = []

    out(f"\nAgent ({a_sym}) vs {opponent} ({o_sym}): {DESCRIPTIONS[opponent]}.")
    out("The agent starts with equal belief in all five opponent types.\n")
    out(str(Board()))
    out("\n" + belief_bars(agent.belief.posterior, shown_truth))

    def on_move(mover: int, before: Board, col: int, after: Board) -> None:
        by_agent = mover == agent_index
        out(f"\n{'Agent' if by_agent else 'Opponent'} ({a_sym if by_agent else o_sym}) plays column {col}")
        out(str(after))
        if not by_agent:
            post = agent.belief.posterior
            history.append(post)
            out(f"\nAgent's belief after {agent.belief.n_updates} opponent move(s):")
            out(belief_bars(post, shown_truth))
            if step:
                input_fn("\n[press Enter to continue] ")
        if delay:
            sleep(delay)

    rng = random.Random(seed)
    first_p, second_p = (agent, opp_player) if agent_first else (opp_player, agent)
    try:
        result, moves = play_game(first_p, second_p, rng, on_move)
    except (GameAborted, EOFError, KeyboardInterrupt):
        out("\nGame aborted.")
        return None

    outcome = result if agent_first else -result  # from the agent's point of view
    verdict = {1: "The agent wins.", 0: "Draw.", -1: "The opponent wins."}[outcome]
    out(f"\n{verdict} ({len(moves)} moves)")
    top = agent.belief.top()
    out(f"Agent's final top guess: {top}" + (f"   (true type: {true_type})" if true_type else ""))
    if true_type:
        reached = first_move_at(history, true_type)
        out(f"Belief in the true type reached 90% after {reached} opponent move(s)." if reached
            else "Belief in the true type never reached 90% in this game.")
    return dict(outcome=outcome, moves=moves, final_belief=agent.belief.posterior,
                top_guess=top, true_type=true_type, history=history)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--opponent", choices=MENU + list(EXTRA), help="skip the menu")
    ap.add_argument("--first", choices=["agent", "opponent"], default="agent", help="who moves first")
    ap.add_argument("--depth", type=int, default=3, help="agent search depth in plies (default: 3)")
    ap.add_argument("--eps", type=float, default=0.1, help="opponent noise, also assumed by the agent (default: 0.1)")
    ap.add_argument("--seed", type=int, default=None, help="random seed (default: different every run)")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds to pause after each move")
    ap.add_argument("--step", action="store_true", help="wait for Enter after every opponent move")
    ap.add_argument("--hide-truth", action="store_true", help="do not mark the true type during the game")
    args = ap.parse_args()
    try:
        opponent = args.opponent or choose_opponent()
    except (EOFError, KeyboardInterrupt):
        print()
        return
    run_demo(opponent, args.first, args.depth, args.eps, args.seed, args.delay, args.hide_truth, args.step)


if __name__ == "__main__":
    main()
