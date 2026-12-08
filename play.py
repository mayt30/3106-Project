#!/usr/bin/env python3
"""Play Connect 4 against the alpha-beta agent in the terminal.

    python play.py                # you are X and move first
    python play.py --second       # the agent moves first
    python play.py --depth 5      # a stronger (slower) agent
"""
import argparse
import random

from c4.agents import MinimaxAgent
from c4.board import Board
from c4.game import play_game


class Human:
    name = "human"

    def choose(self, board: Board, rng: random.Random) -> int:
        print(board)
        while True:
            raw = input("Your move (column 0-6): ").strip()
            if raw.isdigit() and board.can_play(int(raw)):
                return int(raw)
            print("  not a playable column")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--second", action="store_true", help="let the agent move first")
    args = ap.parse_args()
    agent, human = MinimaxAgent(args.depth), Human()
    first, second = (agent, human) if args.second else (human, agent)
    try:
        result, moves = play_game(first, second)
    except (EOFError, KeyboardInterrupt):
        print("\nGame aborted.")
        return
    board = Board.from_moves(moves)
    print(board)
    if result == 0:
        print("Draw.")
    else:
        winner = first if result == 1 else second
        print(f"{'You win!' if winner is human else 'The agent wins.'} ({len(moves)} moves)")


if __name__ == "__main__":
    main()
