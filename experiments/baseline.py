"""Baseline: how does the plain minimax agent (A1) do against each opponent type?

A1 plays `--games` games against every noisy opponent type, moving first in
even-numbered games and second in odd ones.  We report wins/draws/losses, the
mean score (win = 1, draw = 0.5, loss = 0) with a 95% confidence interval, the
mean length of the games A1 won, and the score split by who moved first.

Games are seeded from (seed, opponent, eps, game index), so results are exactly
reproducible.  Several depths can be compared in one run.

Run:  python -m experiments.baseline --games 100
      python -m experiments.baseline --games 100 --depth 2 3 4
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Dict, List

from c4 import metrics
from c4.agents import MinimaxAgent
from c4.game import play_game
from c4.opponents import TYPE_NAMES, NoisyOpponent, Policy, make_policies


def run_game(agent, policy: Policy, opp_name: str, game: int, eps: float, seed: int) -> dict:
    """Play one game of `agent` against a noisy opponent; the agent moves first on even `game`."""
    opponent = NoisyOpponent(policy, eps)
    rng = random.Random(f"{seed}|{opp_name}|{eps}|{game}")
    agent_first = game % 2 == 0
    first, second = (agent, opponent) if agent_first else (opponent, agent)
    result, moves = play_game(first, second, rng)
    return {
        "outcome": result if agent_first else -result,  # from the agent's point of view
        "length": len(moves),
        "agent_first": agent_first,
    }


def print_table(headers, rows, title: str = "") -> None:
    cells = [[str(h) for h in headers]] + [[str(c) for c in row] for row in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    if title:
        print(f"\n{title}")
    for k, row in enumerate(cells):
        print("  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(row, widths))))
        if k == 0:
            print("  ".join("-" * w for w in widths))


def main() -> None:
    p = argparse.ArgumentParser(description="Minimax (A1) vs each opponent type")
    p.add_argument("--games", type=int, default=100, help="games per opponent (default: %(default)s)")
    p.add_argument("--depth", type=int, nargs="+", default=[3], help="search depth(s) in plies (default: 3)")
    p.add_argument("--eps", type=float, default=0.1, help="opponent noise (default: %(default)s)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--opponents", nargs="+", default=list(TYPE_NAMES), choices=TYPE_NAMES)
    p.add_argument("--out", default="results", help="output directory (default: %(default)s)")
    args = p.parse_args()

    policies = make_policies()  # shared across games so the move caches are reused
    summary: Dict[str, Dict[str, dict]] = {}
    for depth in args.depth:
        agent = MinimaxAgent(depth)
        rows, summary[str(depth)] = [], {}
        for opp in args.opponents:
            results: List[dict] = [
                run_game(agent, policies[opp], opp, g, args.eps, args.seed) for g in range(args.games)
            ]
            w, d, l = metrics.wdl(results)
            score, ci = metrics.mean_ci(metrics.game_scores(results))
            win_len = metrics.mean_win_length(results)
            first = [r for r in results if r["agent_first"]]
            second = [r for r in results if not r["agent_first"]]
            s_first = metrics.mean_ci(metrics.game_scores(first))[0]
            s_second = metrics.mean_ci(metrics.game_scores(second))[0]
            summary[str(depth)][opp] = dict(
                w=w, d=d, l=l, score=score, ci=ci, win_length=win_len,
                score_as_first=s_first, score_as_second=s_second,
                mean_length=sum(r["length"] for r in results) / len(results),
            )
            rows.append([opp, f"{w}/{d}/{l}", f"{score:.3f} ± {ci:.3f}",
                         f"{s_first:.2f}", f"{s_second:.2f}",
                         "-" if win_len is None else f"{win_len:.1f}"])
        print_table(["opponent", "W/D/L", "score ± 95% CI", "as first", "as second", "mean win length"],
                    rows, f"A1 minimax, depth {depth}: {args.games} games per opponent, noise {args.eps}")

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "baseline.json")
    with open(path, "w") as f:
        json.dump(dict(args=vars(args), summary=summary), f, indent=2)
    print(f"\nsaved {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
