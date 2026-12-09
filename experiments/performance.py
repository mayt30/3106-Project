"""Does knowing (or inferring) the opponent make the agent play better?

For every opponent type, A1 (minimax), A2 (told the true type) and the adaptive
agent each play `--games` games, moving first in even-numbered games and second in
odd ones.  We report wins/draws/losses, the mean score (win = 1, draw = 0.5), the
mean length of won games, and the *transfer ratio*: the share of A2's improvement
over A1 that the adaptive agent recovers.  All three agents search to the same
depth with the same heuristic, so only their model of the opponent differs.

Run:  python -m experiments.performance --games 100
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

from c4 import metrics, plots
from c4.agents import AdaptiveAgent, KnownTypeAgent, MinimaxAgent
from c4.opponents import TYPE_NAMES, NoisyOpponent, Policy, make_policies

from .baseline import print_table, run_game

AGENTS = (("minimax", "A1 minimax"), ("known", "A2 known"), ("adaptive", "adaptive"))
MIN_SCORE_GAP = 0.03  # below this A2 is not meaningfully better than A1
MIN_LENGTH_GAP = 1.0  # moves


def make_agent(kind: str, opp: str, policies: Dict[str, Policy], eps_model: float, depth: int):
    """Build an agent.  `opp` is only used by the known-type agent (A2)."""
    if kind == "minimax":
        return MinimaxAgent(depth)
    if kind == "known":
        return KnownTypeAgent(NoisyOpponent(policies[opp], eps_model), depth)
    if kind == "adaptive":
        models = {n: NoisyOpponent(policies[n], eps_model) for n in TYPE_NAMES}
        return AdaptiveAgent(models, depth)
    raise ValueError(f"unknown agent kind {kind!r}")


def run_cell(
    kind: str, opp: str, games: int, policies: Dict[str, Policy],
    depth: int, eps: float, eps_model: float, seed: int,
) -> List[dict]:
    agent = make_agent(kind, opp, policies, eps_model, depth)
    return [run_game(agent, policies[opp], opp, g, eps, seed) for g in range(games)]


def fmt_ratio(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def summarise(results: List[dict]) -> dict:
    w, d, l = metrics.wdl(results)
    mean, ci = metrics.mean_ci(metrics.game_scores(results))
    return dict(w=w, d=d, l=l, score=mean, ci=ci, win_length=metrics.mean_win_length(results))


def main() -> None:
    p = argparse.ArgumentParser(description="A1 vs A2 vs adaptive agent")
    p.add_argument("--games", type=int, default=100, help="games per cell (default: %(default)s)")
    p.add_argument("--depth", type=int, default=3, help="search depth in plies (default: %(default)s)")
    p.add_argument("--eps", type=float, default=0.1, help="real opponent noise (default: %(default)s)")
    p.add_argument("--eps-model", type=float, default=None, help="noise the agents assume (default: same as --eps)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--opponents", nargs="+", default=list(TYPE_NAMES), choices=TYPE_NAMES)
    p.add_argument("--out", default="results", help="output directory (default: %(default)s)")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()
    eps_model = args.eps if args.eps_model is None else args.eps_model

    policies = make_policies()  # shared so opponent move caches are reused across agents
    summary: Dict[str, Dict[str, dict]] = {}
    rows = []
    for opp in args.opponents:
        summary[opp] = {}
        for kind, label in AGENTS:
            print(f"  {opp} / {label} ...", end="\r", file=sys.stderr, flush=True)
            res = run_cell(kind, opp, args.games, policies, args.depth, args.eps, eps_model, args.seed)
            s = summary[opp][kind] = summarise(res)
            wl = s["win_length"]
            rows.append([opp if kind == "minimax" else "", label, f"{s['w']}/{s['d']}/{s['l']}",
                         f"{s['score']:.3f} ± {s['ci']:.3f}", "-" if wl is None else f"{wl:.1f}"])
    print(" " * 50, end="\r", file=sys.stderr)
    print_table(["opponent", "agent", "W/D/L", "score ± 95% CI", "mean win length"], rows,
                f"Results over {args.games} games per cell (depth {args.depth}, noise {args.eps}, "
                f"agents assume {eps_model})")

    rows = []
    for opp in args.opponents:
        s = summary[opp]
        t_score = metrics.transfer_ratio(s["minimax"]["score"], s["known"]["score"],
                                         s["adaptive"]["score"], MIN_SCORE_GAP)
        lens = [s[k]["win_length"] for k in ("minimax", "known", "adaptive")]
        t_len = (metrics.transfer_ratio(-lens[0], -lens[1], -lens[2], MIN_LENGTH_GAP)
                 if None not in lens else None)
        s["transfer_score"], s["transfer_length"] = t_score, t_len
        rows.append([opp,
                     f"{s['known']['score'] - s['minimax']['score']:+.3f}",
                     f"{s['adaptive']['score'] - s['minimax']['score']:+.3f}",
                     fmt_ratio(t_score),
                     "-" if None in lens else f"{lens[0] - lens[1]:+.1f}",
                     "-" if None in lens else f"{lens[0] - lens[2]:+.1f}",
                     fmt_ratio(t_len)])
    print_table(["opponent", "A2-A1 score", "adapt-A1 score", "transfer (score)",
                 "A1-A2 win len", "A1-adapt win len", "transfer (win len)"], rows,
                "Share of A2's gain over A1 that the adaptive agent recovers\n"
                "(n/a = A2 is not meaningfully better than A1 on that metric)")

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "performance.json")
    with open(path, "w") as f:
        json.dump(dict(args=vars(args), summary=summary), f, indent=2)
    print(f"\nsaved {path}", file=sys.stderr)

    if not args.no_plots:
        if plots.available():
            plots.grouped_bars(
                args.opponents,
                {label: [summary[o][k]["score"] for o in args.opponents] for k, label in AGENTS},
                args.out, "performance_score.png", "mean score (win=1, draw=0.5)",
                "Playing strength by opponent type",
                errors={label: [summary[o][k]["ci"] for o in args.opponents] for k, label in AGENTS})
        else:
            print("matplotlib not installed: skipping figures (pip install matplotlib)", file=sys.stderr)


if __name__ == "__main__":
    main()
