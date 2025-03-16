"""Bandit environments used by the Chapter 2 experiments."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class GaussianBandit:
    """A k-armed Gaussian bandit with optional random-walk drift.

    Each action has an underlying true value. Rewards are sampled from a unit-
    variance Gaussian centered on that action value. When ``drift_std`` is
    positive, every action value follows an independent Gaussian random walk.
    """

    n_actions: int
    rng: np.random.Generator
    drift_std: float = 0.0
    initial_mean: float = 0.0
    initial_std: float = 1.0
    action_values: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate configuration and initialize the latent action values."""
        if self.n_actions <= 0:
            raise ValueError("n_actions must be positive")
        if self.drift_std < 0.0:
            raise ValueError("drift_std must be non-negative")
        if self.initial_std < 0.0:
            raise ValueError("initial_std must be non-negative")

        self.action_values = self.rng.normal(
            loc=self.initial_mean,
            scale=self.initial_std,
            size=self.n_actions,
        )

    @property
    def optimal_action(self) -> int:
        """Return the action with the largest current expected reward."""
        return int(np.argmax(self.action_values))

    def step(self, action: int) -> float:
        """Sample a reward for ``action`` and then advance the environment."""
        if action < 0 or action >= self.n_actions:
            raise ValueError(f"action must be in [0, {self.n_actions})")

        reward = float(self.rng.normal(loc=self.action_values[action], scale=1.0))
        self._drift()
        return reward

    def _drift(self) -> None:
        """Apply one random-walk update to all action values."""
        if self.drift_std == 0.0:
            return

        self.action_values += self.rng.normal(
            loc=0.0,
            scale=self.drift_std,
            size=self.n_actions,
        )
