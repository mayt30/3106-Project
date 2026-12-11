# Predicting the opponent with Bayesian modelling in Connect 4

COMP 3106 course project. The goal is an agent that infers what kind of player it
is facing from the moves it sees and uses that belief to choose better moves.

So far the repository contains the game simulator, a position heuristic, a
depth-limited alpha-beta agent (A1 in the proposal), the five noisy opponent
types, a baseline experiment measuring A1 against each of them, the Bayesian
belief tracker over opponent type, an experiment measuring how quickly and how
reliably that belief identifies the opponent, expectimax search, the adaptive
agent and the known-type agent (A2), an experiment comparing all three
agents, and robustness experiments (wrong noise levels, opponents outside the five
modelled types, and the hard-to-tell-apart pairs).

Python >= 3.10, standard library only.

```
python -m pytest tests -q     # run the tests
python demo.py                # the demo: watch the agent infer its opponent live
python play.py                # play against the alpha-beta agent (you are X)
python play.py --second --depth 5
python -m experiments.baseline --games 100 --depth 2 3 4   # A1 vs each opponent type
python -m experiments.identification --games 100           # how well is the opponent identified?
python -m experiments.identification --games 100 --player random
python -m experiments.identification --games 100 --player adaptive
python -m experiments.performance --games 100               # A1 vs A2 vs adaptive agent
python -m experiments.robustness --games 50                 # all four robustness parts
python -m experiments.robustness --part pairs --pair-games 200
```

The core code needs only the standard library. `matplotlib` is optional and only
used for the figures written by the experiment scripts.

## What is here

| file | purpose |
|---|---|
| `c4/board.py` | 7x6 bitboard board: legal moves, win detection, position key, text rendering |
| `c4/heuristics.py` | evaluation over the 69 four-cell windows plus a centre-column bonus; a simpler own-lines-only score for the Greedy opponent |
| `c4/search.py` | negamax alpha-beta with centre-first move ordering, and expectimax against an opponent model; both use the same bounded utilities |
| `c4/agents.py` | `MinimaxAgent` (A1), `KnownTypeAgent` (A2), `AdaptiveAgent`, and a `RandomAgent` for testing |
| `c4/game.py` | game loop between two players; calls optional `reset()` / `observe()` hooks so an agent can watch its opponent |
| `c4/opponents.py` | the five opponent types as move distributions, `NoisyOpponent` (policy + epsilon-noise), and three opponents outside the five (`ab3`, `centre`, `switcher`) for the robustness experiments |
| `c4/belief.py` | `BeliefTracker`: Bayesian posterior over opponent types, updated after every observed opponent move |
| `c4/metrics.py` | wins/draws/losses, score with confidence interval, win length; identification accuracy, moves-to-threshold, confusion matrix, per-move KL |
| `c4/plots.py` | optional figures (belief curves, confusion heatmap, grouped bars) |
| `experiments/baseline.py` | plays A1 against every opponent type and records the results |
| `experiments/identification.py` | plays games with a belief tracker watching the opponent (A1, a random player, or the adaptive agent playing); measures identification accuracy, speed and confusion |
| `experiments/performance.py` | A1 vs A2 vs the adaptive agent against each opponent type, with the share of A2's gain the adaptive agent recovers |
| `experiments/robustness.py` | four parts: real noise differs from assumed, assumed noise is wrong, opponents outside the five types, two-way identification of the hard pairs |
| `play.py` | terminal game: human vs alpha-beta |
| `demo.py` | the demo: the adaptive agent plays a chosen opponent (or you) and its belief over the five types is shown as bars after every opponent move |
| `tests/` | win detection in all four directions, no wrap-around between columns, full columns, pruning correctness, tactical play, agent vs random; opponent distributions, noise formula, sampling; belief updates against hand-computed Bayes, convergence on the true type, identification metrics (including tie handling), expectimax against hand-computed expectations, the adaptive agent matching A2 when its belief is certain, game-loop hooks, the out-of-family opponents, two-way (pairwise) identification metrics, the demo's belief display, menu, human input and quitting, reproducibility of the experiments |
| `results/` | output of the experiment scripts (JSON, text tables, figures) |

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

**Agents.** All three agents search to the same depth with the same heuristic and
utilities, so the only difference is what they assume about the opponent.

* **A1 `MinimaxAgent`** assumes the opponent always plays the minimax-best move.
* **A2 `KnownTypeAgent`** is told the true opponent type and runs expectimax over
  that type's exact move distribution. It is the ceiling on what modelling the
  opponent can buy.
* **`AdaptiveAgent`** starts with a uniform belief over the five types, updates it
  after each opponent move, and runs expectimax over the posterior-weighted
  mixture of the types' move distributions.

Expectimax takes the maximum at the agent's moves and the expectation at the
opponent's, and treats the belief as fixed during one search (it does not model
how the belief would change after future moves). It does no pruning, so the
default depth is 3 plies; depth 4 works (`--depth 4`) but takes several seconds a
game for the adaptive agent, since it evaluates all five types at hundreds of
positions per move.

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

**Belief.** `BeliefTracker` holds a distribution over the five types, uniform at
the start. For every observed opponent move it multiplies each type's weight by
the probability that type (with its noise) assigns to that move in the position it
was played in, then renormalises:

    P(type | moves) ∝ P(type) · Π_t P(move_t | board_t, type)

This assumes moves are conditionally independent given the type, i.e. a type has
no memory beyond the current position. Updates are done in log space. A type given
prior 0 stays ruled out. `predict(board)` returns the posterior-weighted mixture
of the types' move distributions, which a planning agent can use.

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

## Identification results

`python -m experiments.identification --games 100` plays A1 (depth 3) against each
type while a `BeliefTracker` watches the opponent's moves; the belief does not
affect play yet, it is only measured. The tracker assumes the true noise (0.1).
Top-1 accuracy counts a tie for the top belief as shared credit, so the uniform
belief at the start is not scored as a correct guess for whichever type is listed
first. Games last a different number of moves, so the number of games reaching
each checkpoint is printed in brackets in the full output.

| true type | accuracy at N=3 | N=5 | N=8 | reached 90% | median moves to 90% |
|---|---|---|---|---|---|
| random | 46% | 56% | 56% (16 games) | 41% | 5 |
| blocker | 52% | 69% | 88% | 38% | 7 |
| greedy | 80% | 100% (49 games) | 100% (7 games) | 96% | 4 |
| ab2 | 81% | 90% | 96% | 94% | 3 |
| ab4 | 86% | 96% | 99% | 94% | 5 |

Observations:

* `greedy`, `ab2` and `ab4` are identified after about 3 to 5 opponent moves
  (median) and almost always correctly by move 8.
* `random` and `blocker` are the hard pair. They behave identically unless a
  position offers an immediate win or block, so the belief stays split between
  them until one occurs. The mean per-move KL divergence between them is about
  0.3 nats, against at least 0.77 for every other pair, and `ab2` against `ab4`
  is the next hardest (0.77 to 0.88).
* A1 wins quickly against weak opponents, which limits how many opponent moves
  are observed (and so how often `random` reaches 90%). With `--player random`
  the games are longer and `random` reaches 90% in 89% of games, though the faster
  types then have fewer late observations because they win sooner.
* Late checkpoints rest on few games (see the brackets in the output), and the
  belief-curve figure only plots points backed by at least `--min-games` games
  (default 10).

Because A1's moves lead to particular positions, these numbers depend on who the
opponent plays against. `--player adaptive` repeats the experiment with the
adaptive agent playing, so its belief steers its own moves:

| true type | accuracy at N=3 | N=5 | N=8 | reached 90% | median moves to 90% |
|---|---|---|---|---|---|
| random | 58% | 46% (35 games) | 36% (11 games) | 43% | 4 |
| blocker | 58% | 86% | 92% | 39% | 8 |
| greedy | 96% | 96% | 100% | 97% | 4 |
| ab2 | 79% | 97% | 100% | 97% | 3 |
| ab4 | 72% | 96% | 100% | 96% | 4 |

The picture is the same: `greedy`, `ab2` and `ab4` are identified within a few
moves and `random` against `blocker` stays the hard pair. The adaptive agent
wins quickly against `random`, so few games last long enough for the later
checkpoints. Output is saved to `results/identification_<player>.json`, with a
text copy and figures alongside.

## Performance results

`python -m experiments.performance --games 100` plays A1, A2 and the adaptive agent
against each type (depth 3, noise 0.1 assumed correctly, 100 games per cell,
alternating who moves first). Score is win = 1, draw = 0.5, loss = 0. The 95%
confidence interval on each score is about ±0.06 to ±0.09 at this sample size.

| opponent | A1 score | A2 score | adaptive score | A1 win length | A2 win length | adaptive win length |
|---|---|---|---|---|---|---|
| random | 1.000 | 1.000 | 1.000 | 11.5 | 8.7 | 9.7 |
| blocker | 0.970 | 1.000 | 0.990 | 14.8 | 14.3 | 14.4 |
| greedy | 0.750 | 0.880 | 0.880 | 9.0 | 13.3 | 13.2 |
| ab2 | 0.730 | 0.705 | 0.690 | 26.1 | 25.8 | 25.5 |
| ab4 | 0.595 | 0.715 | 0.725 | 30.6 | 24.3 | 24.3 |

The *transfer ratio* is the share of A2's gain over A1 that the adaptive agent
recovers, (adaptive - A1) / (A2 - A1). It is only reported where A2 is meaningfully
better than A1 (a score gap of at least 0.03).

* Where A2 clearly beats A1 (`greedy`: +0.13, `ab4`: +0.12 in score), the adaptive
  agent matches A2 (transfer ratios 1.00 and 1.08). With 100 games these gaps are only about
  two standard errors, so use more games before quoting them as firm.
* Against `random` all three win every game; opponent modelling shows up as
  faster wins (A1 11.5 moves, adaptive 9.7, A2 8.7).
* Against `blocker` the gains are within noise, and against `ab2` A2 is not
  better than A1 at all, so there is nothing to transfer (the adaptive agent's -0.04 is within
  noise). Playing against the exact opponent model does not guarantee beating minimax at a shallow depth.
* Win length only counts won games, so read it next to the score (for `greedy`
  the models win more games, and the extra wins are longer ones).

The results for A2 and the adaptive agent can differ by a few games between
machines (the identification and baseline runs reproduced exactly, these did not),
probably because tiny floating-point differences in `tanh`/`log` change how
near-ties between moves break. The tables show one run; `results/performance.json`
holds its exact numbers.

## Robustness results

`python -m experiments.robustness --games 50` (adaptive agent and A1 at depth 3).
The agent always models the five types with noise 0.1 unless stated. Accuracy is
top-1 after 5 opponent moves, with ties sharing credit; the number of games that
lasted that long is in the full output (`results/robustness_*.txt`). With 50 games
per cell, differences below about 0.1 in score are within noise, and as before the
adaptive agent's numbers can differ by a few games between machines.

**Real noise differs from the assumed 0.1.** Mean accuracy over the five types falls
from about 0.90 at noise 0 to 0.84 to 0.85 at 0.05 and 0.1, 0.82 at 0.2, 0.68 at 0.3
and 0.49 at 0.5 (`results/robustness_noise.png`). The types that are identified well
at noise 0.1 degrade most: `ab2` goes from 99% at noise 0.1 to 33% at 0.5, `ab4` from
96% to 54% and `greedy` from 96% to 43%. The playing-strength gain over A1 moves the
other way for `ab4`: the adaptive agent beats A1 by +0.47 in score against a
noise-free `ab4`, +0.20 at 0.05, +0.13 at 0.1, +0.09 at 0.2, and about zero from 0.3
(`greedy`: +0.30 at noise 0 and 0.05, then +0.04 to +0.10). Opponents that are *less*
noisy than assumed are the easiest to exploit. Against `ab2` there is no consistent
gain: the sign flips between noise levels (+0.07 at 0, -0.16 at 0.1). With 50 games
per cell that is within noise; the 100-game performance run, which includes these
same 50 games, gives -0.04 at noise 0.1.

**Wrongly assumed noise (real noise 0.1).** Assuming 0.01 or 0.1 gives similar
accuracy (for example `ab4` 95% and 96%, `ab2` 94% and 99%), but assuming 0.3 hurts
`ab4` (73%), `ab2` (79%) and `blocker` (67%): over-estimating the noise makes the
agent discount the informative moves of the precise types.

**Opponents outside the five types** (50 games each):

| opponent | A1 W/D/L | adaptive W/D/L | where the belief goes (end of game) |
|---|---|---|---|
| `ab3` (alpha-beta depth 3) | 39/2/9 | 44/1/5 | `ab2` 0.44, `ab4` 0.23, `blocker` 0.21 |
| `centre` (tactics-blind, prefers the centre) | 50/0/0 | 50/0/0 | `random` 0.50, `greedy` 0.26, `blocker` 0.18 |
| `switcher` (random, then `ab4` after 12 stones) | 49/0/1 | 49/0/1 | `random` 0.72, `blocker` 0.20 |

The agent blames the *nearest* known type: `ab3` is mostly read as `ab2` or `ab4`,
and `centre`, which matches none of the types, leaves the belief spread out with no
clear winner. The `switcher` violates the assumption that one fixed type plays the
whole game: the belief stays on `random` (the early behaviour) even after the
opponent starts playing like `ab4`, probably because games end soon after the
switch and the early evidence outweighs it. None of the three hurts the agent's
results here, since A1 already beats them, so the interesting output is the
belief, not the win count.

**Hard-to-tell-apart pairs** (`--part pairs`, 200 games per type). The sparring
partner is chosen to keep games long: a random player for `random` vs `blocker`,
minimax for `ab2` vs `ab4`. Accuracy is the two-way choice between the pair only,
and "reached 90%" means P(true) / (P(true) + P(other)) reaches 0.9.

| true type | player | N=3 | N=5 | N=8 | N=12 | reached 90% | median moves |
|---|---|---|---|---|---|---|---|
| `random` (vs `blocker`) | random | 52% | 66% | 83% | 88% | 91% | 6 |
| `blocker` (vs `random`) | random | 54% | 60% | 74% | 85% | 48% | 9 |
| `ab2` (vs `ab4`) | minimax | 86% | 90% | 99% | 99% | 93% | 3 |
| `ab4` (vs `ab2`) | minimax | 92% | 97% | 99% | 100% | 95% | 5 |

`random` vs `blocker` is the genuinely hard pair, and the difficulty is lopsided:
a blocker only differs from a random player in positions that offer a win or a
block, so the belief reaches `blocker` slowly (48% of games reach 90%, median 9
moves) while a stretch of unblocked threats moves it to `random` quickly. `ab2` vs
`ab4` separate within 3 to 5 moves once the games are long enough.

## Demo

```
python demo.py                          # pick an opponent from a menu
python demo.py --opponent ab4           # random | blocker | greedy | ab2 | ab4
python demo.py --opponent human         # you are the opponent
python demo.py --opponent switcher      # an opponent the agent has no model for (also ab3, centre)
```

The adaptive agent (X) plays the chosen opponent (O). It starts with equal belief in
the five types, and after every opponent move the demo prints the board and the
agent's updated belief as bars. The true type is marked beside its bar, and at the
end the demo shows the agent's final guess and how many opponent moves it took for the
belief in the true type to reach 90%.

Options for presenting: `--step` waits for Enter after each opponent move,
`--delay 1.5` pauses after every move, `--hide-truth` leaves the true type unmarked
during the game (it is revealed at the end), `--first opponent` lets the opponent
move first, `--seed 3` replays the same game, `--depth` and `--eps` change the agent's
search depth and the noise level. Against a human the type is never revealed, so the
bars show what the agent makes of your play: try blocking every threat, or ignoring
them, and watch `blocker`, `random` and `greedy` trade places. Output is plain ASCII,
so it displays correctly in any terminal.

## Status

- [x] Connect 4 simulator with win detection and tests
- [x] Position heuristic
- [x] Alpha-beta agent (A1)
- [x] Five noisy opponent types
- [x] Baseline: A1 against each opponent type
- [x] Bayesian belief update over opponent type
- [x] Identification experiments (accuracy by move, moves to threshold, confusion matrix)
- [x] Adaptive agent and known-type agent (A2)
- [x] Playing-strength comparison (A1 vs A2 vs adaptive)
- [x] Robustness experiments (wrong noise level, opponents outside the five types, hard pairs)
- [x] Demo
