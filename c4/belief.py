"""Bayesian belief over the opponent's type.

The hypotheses are `NoisyOpponent` models.  After every observed opponent move
the posterior is multiplied by the likelihood of that move in the position it
was played in and renormalised::

    P(type | moves) ∝ P(type) * prod_t P(move_t | board_t, type)

This treats moves as conditionally independent given the type (no memory of
earlier moves), which is the main modelling assumption.  Updates are done in log
space for numerical stability.
"""
from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional

from .board import Board
from .opponents import NoisyOpponent


class BeliefTracker:
    def __init__(
        self,
        models: Mapping[str, NoisyOpponent],
        prior: Optional[Mapping[str, float]] = None,
    ):
        self.models = dict(models)
        self.names = list(self.models)
        if prior is None:
            prior = {n: 1.0 / len(self.names) for n in self.names}
        if any(prior[n] < 0 for n in self.names):
            raise ValueError("prior probabilities must be non-negative")
        total = sum(prior[n] for n in self.names)
        if total <= 0:
            raise ValueError("prior must have positive total mass")
        self._prior = {n: prior[n] / total for n in self.names}
        self.reset()

    def reset(self) -> None:
        # a prior of exactly 0 means the type is ruled out from the start
        self._log_post = {n: math.log(p) if p > 0.0 else -math.inf for n, p in self._prior.items()}
        self.n_updates = 0

    # ------------------------------------------------------------------ update
    def update(self, board: Board, col: int) -> Dict[str, float]:
        """Condition on the opponent playing `col` in position `board`."""
        for n, model in self.models.items():
            p = model.move_prob(board, col)
            self._log_post[n] += math.log(p) if p > 0.0 else -1e9
        shift = max(self._log_post.values())
        for n in self._log_post:  # keep log-values bounded
            self._log_post[n] -= shift
        self.n_updates += 1
        return self.posterior

    # ------------------------------------------------------------------ queries
    @property
    def posterior(self) -> Dict[str, float]:
        z = sum(math.exp(v) for v in self._log_post.values())
        return {n: math.exp(v) / z for n, v in self._log_post.items()}

    def top(self) -> str:
        post = self.posterior
        return max(post, key=post.get)

    def predict(
        self, board: Board, posterior: Optional[Mapping[str, float]] = None
    ) -> Dict[int, float]:
        """Posterior-weighted mixture of the types' move distributions.

        Pass a fixed `posterior` snapshot to avoid recomputing it on every call
        (the agent does this while searching).
        """
        post = self.posterior if posterior is None else posterior
        mix: Dict[int, float] = {}
        for n, w in post.items():
            if w < 1e-12:
                continue
            for c, p in self.models[n].move_probs(board).items():
                mix[c] = mix.get(c, 0.0) + w * p
        return mix
