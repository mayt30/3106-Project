"""Robustness: what happens when the agent's assumptions are wrong?

Four parts (run one with --part, default all):

noise     the real opponent's noise differs from the 0.1 the agent assumes
assumed   the real noise stays at 0.1 but the agent assumes a different value
outside   opponents that are NOT among the five modelled types:
            ab3      alpha-beta depth 3 (between the modelled ab2 and ab4)
            centre   tactics-blind player that prefers central columns
            switcher random for the first 12 stones, then like ab4
          (the agent has to blame one of the five known types)
pairs     the hard-to-tell-apart pairs (random vs blocker, ab2 vs ab4): two-way
          identification accuracy and how many opponent moves it takes

The first three use the adaptive agent as the player and compare its playing
strength with plain minimax (A1) on the same games.  The `pairs` part chooses the
sparring partner that keeps games long enough to see many opponent moves: a random
player against random/blocker (minimax would beat them within a few moves) and
minimax against ab2/ab4 (a random player would lose to them almost at once).

Run:  python -m experiments.robustness --games 50
      python -m experiments.robustness --part pairs --games 200
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from typing import Dict, List

from c4 import metrics, plots
from c4.agents import RandomAgent
from c4.opponents import TYPE_NAMES, make_outside_policies, make_policies

from .identification import pct, print_table, run_game
from .performance import make_agent

N_CHECK = 5  # games against weak opponents end early, so keep N small
NOISE_LEVELS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
ASSUMED_LEVELS = (0.01, 0.1, 0.3)
OUTSIDE = ("ab3", "centre", "switcher")
# (type A, type B, sparring partner that keeps games long)
HARD_PAIRS = (("random", "blocker", "random"), ("ab2", "ab4", "minimax"))
PAIR_CHECKPOINTS = (3, 5, 8, 12)


def play_cell(kind, opp, games, policies, depth, eps_true, eps_model, seed) -> List[dict]:
    """Play `games` games of agent `kind` against `opp`; each result has the belief trajectory."""
    player = RandomAgent() if kind == "random" else make_agent(kind, opp, policies, eps_model, depth)
    return [run_game(player, policies, opp, g, eps_true, eps_model, seed) for g in range(games)]


def score(results) -> float:
    return metrics.mean_ci(metrics.game_scores(results))[0]


def mean_belief(results, n=None):
    """Average belief vector over games, at opponent move n (None = end of game)."""
    rows = []
    for r in results:
        if not r["beliefs"]:
            continue
        if n is None:
            rows.append(r["beliefs"][-1])
        elif len(r["beliefs"]) >= n:
            rows.append(r["beliefs"][n - 1])
    if not rows:
        return None
    return [sum(row[j] for row in rows) / len(rows) for j in range(len(TYPE_NAMES))]


# ---------------------------------------------------------------------------
def noise_part(args, policies):
    acc, gain = {}, {}
    for e in NOISE_LEVELS:
        for o in TYPE_NAMES:
            print(f"  noise {e}: {o} ...", end="\r", file=sys.stderr, flush=True)
            ad = play_cell("adaptive", o, args.games, policies, args.depth, e, args.eps, args.seed)
            mm = play_cell("minimax", o, args.games, policies, args.depth, e, args.eps, args.seed)
            acc[(e, o)] = metrics.accuracy_at(ad, N_CHECK)
            gain[(e, o)] = score(ad) - score(mm)
    print(" " * 40, end="\r", file=sys.stderr)
    print_table(["true type"] + [f"eps={e}" for e in NOISE_LEVELS],
                [[o] + [f"{pct(acc[(e, o)][0])} ({acc[(e, o)][1]})" for e in NOISE_LEVELS] for o in TYPE_NAMES],
                f"Top-1 accuracy after {N_CHECK} opponent moves (games reaching it in brackets); "
                f"the agent assumes eps={args.eps}")
    print_table(["true type"] + [f"eps={e}" for e in NOISE_LEVELS],
                [[o] + [f"{gain[(e, o)]:+.2f}" for e in NOISE_LEVELS] for o in TYPE_NAMES],
                "Adaptive score minus minimax score (same games)")
    mean_acc = []
    for e in NOISE_LEVELS:
        vals = [acc[(e, o)][0] for o in TYPE_NAMES if acc[(e, o)][1] > 0]
        mean_acc.append(sum(vals) / len(vals) if vals else float("nan"))
    if not args.no_plots:
        if plots.available():
            plots.lines(NOISE_LEVELS, {"mean top-1 accuracy": mean_acc}, args.out, "robustness_noise.png",
                        "real opponent noise (eps)", f"accuracy after {N_CHECK} opponent moves",
                        f"Identification vs. opponent noise (agent assumes {args.eps})", ylim=(0, 1.02))
    return dict(accuracy={f"{e}|{o}": list(v) for (e, o), v in acc.items()},
                gain={f"{e}|{o}": v for (e, o), v in gain.items()})


def assumed_part(args, policies):
    out = {}
    for m in ASSUMED_LEVELS:
        for o in TYPE_NAMES:
            print(f"  assumed {m}: {o} ...", end="\r", file=sys.stderr, flush=True)
            ad = play_cell("adaptive", o, args.games, policies, args.depth, args.eps, m, args.seed)
            out[(m, o)] = metrics.accuracy_at(ad, N_CHECK)
    print(" " * 40, end="\r", file=sys.stderr)
    print_table(["true type"] + [f"assumes eps={m}" for m in ASSUMED_LEVELS],
                [[o] + [f"{pct(out[(m, o)][0])} ({out[(m, o)][1]})" for m in ASSUMED_LEVELS] for o in TYPE_NAMES],
                f"Top-1 accuracy after {N_CHECK} opponent moves (games reaching it in brackets); "
                f"true eps={args.eps}")
    return {f"{m}|{o}": list(v) for (m, o), v in out.items()}


def outside_part(args, policies):
    out, rows = {}, []
    for o in OUTSIDE:
        print(f"  outside: {o} ...", end="\r", file=sys.stderr, flush=True)
        mm = play_cell("minimax", o, args.games, policies, args.depth, args.eps, args.eps, args.seed)
        ad = play_cell("adaptive", o, args.games, policies, args.depth, args.eps, args.eps, args.seed)
        out[o] = dict(minimax=metrics.wdl(mm), adaptive=metrics.wdl(ad),
                      belief_mid=mean_belief(ad, N_CHECK), belief_final=mean_belief(ad, None))
        rows.append([o, "{}/{}/{}".format(*out[o]["minimax"]), "{}/{}/{}".format(*out[o]["adaptive"])])
    print(" " * 40, end="\r", file=sys.stderr)
    print_table(["opponent", "A1 minimax W/D/L", "adaptive W/D/L"], rows,
                "Opponents outside the five modelled types")
    for label, key in ((f"after opponent move {N_CHECK}", "belief_mid"), ("at end of game", "belief_final")):
        print_table(["true opponent"] + list(TYPE_NAMES),
                    [[o] + (["-"] * 5 if out[o][key] is None else [f"{v:.2f}" for v in out[o][key]])
                     for o in OUTSIDE],
                    f"Mean belief {label}: which known type does the agent blame?")
    return out


def pairs_part(args, policies):
    games = args.pair_games
    out, rows = {}, []
    for a, b, partner in HARD_PAIRS:
        results = []
        for o in (a, b):
            print(f"  pairs: {o} ...", end="\r", file=sys.stderr, flush=True)
            results += play_cell(partner, o, games, policies, args.depth, args.eps, args.eps, args.seed)
        for true, other in ((a, b), (b, a)):
            hits = metrics.pairwise_moves_to_threshold(results, true, other, args.threshold)
            reached = [h for h in hits if h is not None]
            accs = {n: metrics.pairwise_accuracy_at(results, true, other, n) for n in PAIR_CHECKPOINTS}
            out[f"{true}|{other}"] = dict(
                partner=partner, accuracy={n: list(v) for n, v in accs.items()},
                reached=len(reached) / len(hits), median=statistics.median(reached) if reached else None)
            rows.append([f"{true} (vs {other})", partner] +
                        [f"{pct(accs[n][0])} ({accs[n][1]})" for n in PAIR_CHECKPOINTS] +
                        [pct(len(reached) / len(hits)), "-" if not reached else f"{statistics.median(reached):.1f}"])
    print(" " * 40, end="\r", file=sys.stderr)
    print_table(["true type", "player"] + [f"N={n}" for n in PAIR_CHECKPOINTS] +
                [f"reached {args.threshold:.0%}", "median moves"], rows,
                f"Two-way identification of hard pairs, {games} games per type "
                f"(games lasting that long in brackets)")
    return out


# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Robustness experiments")
    p.add_argument("--part", choices=["noise", "assumed", "outside", "pairs", "all"], default="all")
    p.add_argument("--games", type=int, default=50, help="games per cell (default: %(default)s)")
    p.add_argument("--pair-games", type=int, default=200, help="games per type in the pairs part (default: %(default)s)")
    p.add_argument("--depth", type=int, default=3, help="search depth in plies (default: %(default)s)")
    p.add_argument("--eps", type=float, default=0.1, help="baseline noise (real and assumed; default: %(default)s)")
    p.add_argument("--threshold", type=float, default=0.9, help="two-way belief threshold for the pairs part")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results", help="output directory (default: %(default)s)")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()

    five = make_policies()
    policies = {**five, **make_outside_policies(five)}  # share caches with the five types
    summary: Dict[str, dict] = {}
    for part, fn in (("noise", noise_part), ("assumed", assumed_part),
                     ("outside", outside_part), ("pairs", pairs_part)):
        if args.part in (part, "all"):
            summary[part] = fn(args, policies)

    os.makedirs(args.out, exist_ok=True)
    name = "robustness.json" if args.part == "all" else f"robustness_{args.part}.json"
    path = os.path.join(args.out, name)
    with open(path, "w") as f:
        json.dump(dict(args=vars(args), summary=summary), f, indent=2)
    print(f"\nsaved {path}", file=sys.stderr)
    if not args.no_plots and not plots.available():
        print("matplotlib not installed: skipping figures (pip install matplotlib)", file=sys.stderr)


if __name__ == "__main__":
    main()
