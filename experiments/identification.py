"""Identification: how well and how fast does the belief tracker work out who it is playing?

A player (A1 minimax by default) plays `--games` games against each of the five
noisy opponent types while a `BeliefTracker` watches the opponent's moves.  For
the minimax and random players the belief does not influence play and is only
measured; with `--player adaptive` the adaptive agent plays, and its own belief
steers its moves (the tracker here records the same posterior).  After every
opponent move we record the posterior and report

* top-1 accuracy after N opponent moves,
* how many opponent moves until P(true type) first reaches a threshold,
* a confusion matrix of the top guess,
* the mean per-move KL divergence between the true type and each other type,
  a direct measure of which pairs are hard to tell apart.

Tied top beliefs share credit (see `metrics._top_set`), so a uniform belief is
not counted as a correct guess for whichever type happens to be listed first.

Run:  python -m experiments.identification --games 100
      python -m experiments.identification --games 100 --player random
      python -m experiments.identification --games 100 --player adaptive
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
from typing import Dict, List

from c4 import metrics, plots
from c4.agents import AdaptiveAgent, MinimaxAgent, RandomAgent
from c4.belief import BeliefTracker
from c4.game import play_game
from c4.opponents import TYPE_NAMES, NoisyOpponent, Policy, make_policies

CHECKPOINTS = (1, 2, 3, 5, 8, 10, 15)


def kl_divergence(p: Dict[int, float], q: Dict[int, float]) -> float:
    """KL(p || q) in nats over the same set of moves."""
    return sum(v * math.log(v / q[c]) for c, v in p.items() if v > 0.0)


def run_game(
    player, policies: Dict[str, Policy], opp_name: str, game: int,
    eps_true: float, eps_model: float, seed: int,
) -> dict:
    """Play one game; a belief tracker watches every opponent move.

    The player moves first in even-numbered games and second in odd ones.
    """
    opponent = NoisyOpponent(policies[opp_name], eps_true)
    models = {n: NoisyOpponent(policies[n], eps_model) for n in TYPE_NAMES}
    tracker = BeliefTracker(models)  # uniform prior
    rng = random.Random(f"{seed}|{opp_name}|{eps_true}|{game}")
    player_first = game % 2 == 0
    opp_index = 1 if player_first else 0
    beliefs: List[List[float]] = []
    kl_rows: List[List[float]] = []

    def on_move(mover: int, before, col: int, after) -> None:
        if mover != opp_index:
            return
        true = opponent.move_probs(before)
        kl_rows.append([kl_divergence(true, models[n].move_probs(before)) for n in TYPE_NAMES])
        post = tracker.update(before, col)
        beliefs.append([post[n] for n in TYPE_NAMES])

    first, second = (player, opponent) if player_first else (opponent, player)
    result, moves = play_game(first, second, rng, on_move)
    return {
        "opp": opp_name,
        "game": game,
        "outcome": result if player_first else -result,
        "length": len(moves),
        "beliefs": beliefs,
        "kl": kl_rows,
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


def fmt_count(v: float) -> str:
    """Whole numbers as integers; shared-credit fractions to one decimal place."""
    return f"{v:.0f}" if abs(v - round(v)) < 1e-9 else f"{v:.1f}"


def pct(x: float) -> str:
    return "n/a" if x != x else f"{100 * x:.0f}%"


def main() -> None:
    p = argparse.ArgumentParser(description="Opponent identification experiment")
    p.add_argument("--games", type=int, default=100, help="games per opponent type (default: %(default)s)")
    p.add_argument("--player", choices=["minimax", "random", "adaptive"], default="minimax",
                   help="who plays against the opponent while the belief watches (default: %(default)s)")
    p.add_argument("--depth", type=int, default=3, help="minimax depth (default: %(default)s)")
    p.add_argument("--eps", type=float, default=0.1, help="real opponent noise (default: %(default)s)")
    p.add_argument("--eps-model", type=float, default=None, help="noise the tracker assumes (default: same as --eps)")
    p.add_argument("--threshold", type=float, default=0.9, help="belief threshold for moves-to-identify")
    p.add_argument("--confusion-at", type=int, default=8, help="opponent move N for the confusion matrix")
    p.add_argument("--min-games", type=int, default=10,
                   help="only plot belief-curve points backed by at least this many games (default: %(default)s)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results", help="output directory (default: %(default)s)")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()
    eps_model = args.eps if args.eps_model is None else args.eps_model

    policies = make_policies()
    if args.player == "minimax":
        player = MinimaxAgent(args.depth)
    elif args.player == "random":
        player = RandomAgent()
    else:
        player = AdaptiveAgent({n: NoisyOpponent(policies[n], eps_model) for n in TYPE_NAMES}, args.depth)
    results = [
        run_game(player, policies, opp, g, args.eps, eps_model, args.seed)
        for opp in TYPE_NAMES for g in range(args.games)
    ]
    by_opp = {o: [r for r in results if r["opp"] == o] for o in TYPE_NAMES}
    print(f"Player: {player.name}; {args.games} games per opponent; "
          f"true noise {args.eps}, tracker assumes {eps_model}")

    # --- accuracy by number of observed opponent moves ------------------------
    rows = []
    for o in TYPE_NAMES:
        row = [o]
        for n in CHECKPOINTS:
            acc, cnt = metrics.accuracy_at(by_opp[o], n)
            row.append(f"{pct(acc)} ({cnt})")
        rows.append(row)
    print_table(["true type"] + [f"N={n}" for n in CHECKPOINTS], rows,
                "Top-1 accuracy after N opponent moves  (games lasting that long in brackets)")

    # --- moves to threshold ----------------------------------------------------
    rows, speed = [], {}
    for o in TYPE_NAMES:
        hits = metrics.moves_to_threshold(by_opp[o], args.threshold)
        reached = [h for h in hits if h is not None]
        speed[o] = dict(reached=len(reached) / len(hits),
                        median=statistics.median(reached) if reached else None,
                        mean=statistics.mean(reached) if reached else None)
        rows.append([o, pct(speed[o]["reached"]),
                     "-" if not reached else f"{speed[o]['median']:.1f}",
                     "-" if not reached else f"{speed[o]['mean']:.1f}"])
    print_table(["true type", f"reached {args.threshold:.0%}", "median moves", "mean moves"], rows,
                f"Opponent moves until P(true type) >= {args.threshold:.0%}")

    # --- confusion matrices ----------------------------------------------------
    confusions = {}
    for label, n in ((f"after opponent move {args.confusion_at}", args.confusion_at), ("at end of game", None)):
        counts = metrics.confusion_matrix(results, n)
        confusions[label] = counts
        rows = [[t] + [fmt_count(counts[t][g]) for g in TYPE_NAMES] for t in TYPE_NAMES]
        print_table(["true \\ guess"] + list(TYPE_NAMES), rows, f"Confusion matrix ({label})")

    # --- separability (KL) -----------------------------------------------------
    kl = {o: metrics.mean_kl(by_opp[o]) for o in TYPE_NAMES}
    rows = [[o] + ["-" if g == o else f"{kl[o][g]:.3f}" for g in TYPE_NAMES] for o in TYPE_NAMES]
    print_table(["true \\ model"] + list(TYPE_NAMES), rows,
                "Mean per-move KL(true || model) in nats  (small = hard to tell apart)")

    os.makedirs(args.out, exist_ok=True)
    name = f"identification_{args.player}"
    path = os.path.join(args.out, f"{name}.json")
    with open(path, "w") as f:
        json.dump(dict(
            args=vars(args), checkpoints=CHECKPOINTS,
            accuracy={o: {n: metrics.accuracy_at(by_opp[o], n) for n in CHECKPOINTS} for o in TYPE_NAMES},
            speed=speed, confusion=confusions, kl=kl), f, indent=2)
    print(f"\nsaved {path}", file=sys.stderr)

    if not args.no_plots:
        if plots.available():
            curves = {
                o: [m if cnt >= args.min_games else float("nan")
                    for m, cnt in metrics.mean_true_belief_curve(by_opp[o], 15)]
                for o in TYPE_NAMES
            }
            plots.belief_curves(curves, args.out, f"{name}_belief_curves.png")
            plots.confusion_heatmap(confusions[f"after opponent move {args.confusion_at}"], args.out,
                                    f"Top guess after {args.confusion_at} opponent moves", f"{name}_confusion.png")
        else:
            print("matplotlib not installed: skipping figures (pip install matplotlib)", file=sys.stderr)


if __name__ == "__main__":
    main()
