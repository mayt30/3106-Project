# Predicting the opponent with Bayesian modelling in Connect 4

COMP 3106 course project. The goal is an agent that infers what kind of player it
is facing from the moves it sees and uses that belief to choose better moves.

So far the repository contains the game simulator, a position heuristic, and a
depth-limited alpha-beta agent (A1 in the proposal), which the rest of the
project builds on.

Python >= 3.10, standard library only.

```
python -m pytest tests -q     # run the tests
python play.py                # play against the alpha-beta agent (you are X)
python play.py --second --depth 5
```

## What is here

| file | purpose |
|---|---|
| `c4/board.py` | 7x6 bitboard board: legal moves, win detection, position key, text rendering |
| `c4/heuristics.py` | evaluation over the 69 four-cell windows plus a centre-column bonus |
| `c4/search.py` | negamax alpha-beta with centre-first move ordering and bounded utilities |
| `c4/agents.py` | `MinimaxAgent` (A1) and a `RandomAgent` for testing |
| `c4/game.py` | game loop between two players |
| `play.py` | terminal game: human vs alpha-beta |
| `tests/` | win detection in all four directions, no wrap-around between columns, full columns, pruning correctness, tactical play, agent vs random |

## Design notes

**Board.** Each column uses 7 bits (6 cells plus an always-empty sentinel) so
shifting a bitboard can never wrap a line from one column into the next. The board
stores the stones of the player to move and of both players together; `play`
returns a new immutable board. `key()` is a unique integer per position, which
planned caching of opponent move distributions will use. (The representation
follows Pascal Pons' Connect 4 solver write-up.)

**Heuristic.** From the point of view of the player to move: each window with
stones of only one player scores 2 (two stones) or 10 (three stones) for that
player, and centre-column stones are worth 3 each. Windows holding both players'
stones are dead and score nothing.

**Search.** Values are utilities in [-1, 1]: a win after `n` stones is
`1 - 0.001 n` (faster wins and slower losses are better), a draw is 0, and a
non-terminal leaf is `0.9 * tanh(heuristic / 30)` so it never outranks a real
win or loss. Alpha-beta tries centre columns first, which prunes best in
Connect 4, and takes an immediate win without searching further. Depth is counted
in plies. Ties go to the centre-most column, so the agent is deterministic.

## Status

- [x] Connect 4 simulator with win detection and tests
- [x] Position heuristic
- [x] Alpha-beta agent (A1)
- [ ] Five noisy opponent types
- [ ] Bayesian belief update over opponent type
- [ ] Adaptive agent and known-type agent (A2)
- [ ] Experiments (identification, playing strength, robustness)
- [ ] Demo
