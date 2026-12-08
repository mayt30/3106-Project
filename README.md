# Predicting the opponent with Bayesian modelling in Connect 4

COMP 3106 course project. The goal is an agent that infers what kind of player it
is facing from the moves it sees and uses that belief to choose better moves.

So far the repository contains the game simulator, a position heuristic, a
depth-limited alpha-beta agent (A1 in the proposal), the five noisy opponent
types, and a baseline experiment measuring A1 against each of them.

Python >= 3.10, standard library only.

```
python -m pytest tests -q     # run the tests
python play.py                # play against the alpha-beta agent (you are X)
python play.py --second --depth 5
python -m experiments.baseline --games 100 --depth 2 3 4   # A1 vs each opponent type
```

## What is here

| file | purpose |
|---|---|
| `c4/board.py` | 7x6 bitboard board: legal moves, win detection, position key, text rendering |
| `c4/heuristics.py` | evaluation over the 69 four-cell windows plus a centre-column bonus; a simpler own-lines-only score for the Greedy opponent |
| `c4/search.py` | negamax alpha-beta with centre-first move ordering and bounded utilities |
| `c4/agents.py` | `MinimaxAgent` (A1) and a `RandomAgent` for testing |
| `c4/game.py` | game loop between two players |
| `c4/opponents.py` | the five opponent types as move distributions, and `NoisyOpponent` (policy + epsilon-noise) |
| `c4/metrics.py` | wins/draws/losses, mean score with confidence interval, win length |
| `experiments/baseline.py` | plays A1 against every opponent type and records the results |
| `play.py` | terminal game: human vs alpha-beta |
| `tests/` | win detection in all four directions, no wrap-around between columns, full columns, pruning correctness, tactical play, agent vs random; opponent distributions, noise formula, sampling; metrics and reproducibility of the baseline games |
| `results/` | output of the experiment scripts (JSON) |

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

**Opponent types.** Each type is a *policy*: a function from a position to a
noiseless move distribution `pi(c | board)`.

| type | behaviour |
|---|---|
| `random` | uniform over legal columns |
| `blocker` | win if possible, else block an immediate loss, else random |
| `greedy` | one-ply lookahead scored by a simple heuristic that only rewards its *own* lines and the centre, so it never reasons about the other player's threats |
| `ab2`, `ab4` | alpha-beta of depth 2 and 4 with the main heuristic; ties broken uniformly |

`NoisyOpponent` adds epsilon-noise (default 0.1):

    P(c | board) = eps / |legal| + (1 - eps) * pi(c | board)

so every legal move has non-zero probability and the exact probability of any
move is available (`move_probs`). Policies cache their distribution per position.

## Baseline results

`python -m experiments.baseline --games 100 --depth 2 3 4` plays A1 against each
type, moving first in even-numbered games and second in odd ones. Games are
seeded from (seed, opponent, noise, game index), so the numbers below reproduce
exactly. Noise is 0.1. "Score" is win = 1, draw = 0.5, loss = 0.

Depth 3 (the depth used for the experiments), 100 games per opponent:

| opponent | W/D/L | score | as first | as second |
|---|---|---|---|---|
| random | 100/0/0 | 1.000 | 1.00 | 1.00 |
| blocker | 97/0/3 | 0.970 | 1.00 | 0.94 |
| greedy | 75/0/25 | 0.750 | 1.00 | 0.50 |
| ab2 | 68/10/22 | 0.730 | 0.68 | 0.78 |
| ab4 | 56/7/37 | 0.595 | 0.66 | 0.53 |

Observations: A1 is not a perfect player, so it does not win everything. The
score is lowest against `ab4`. Against `greedy`, depth-3 A1 loses half its games
when `greedy` moves first, while at depth 4 it wins all of them, which suggests
a three-ply search sometimes misses a threat that `greedy` builds. Differences
between depths against `ab2` and `ab4` are within the confidence intervals at 100
games (about ±0.08–0.09), so run more games before comparing them. Full output,
including depth 2 and 4, is in `results/baseline.json`.

## Status

- [x] Connect 4 simulator with win detection and tests
- [x] Position heuristic
- [x] Alpha-beta agent (A1)
- [x] Five noisy opponent types
- [x] Baseline: A1 against each opponent type
- [ ] Bayesian belief update over opponent type
- [ ] Adaptive agent and known-type agent (A2)
- [ ] Experiments (identification, playing strength, robustness)
- [ ] Demo
