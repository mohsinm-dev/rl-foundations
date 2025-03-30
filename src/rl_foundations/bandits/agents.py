"""Action-selection methods for multi-armed bandit experiments."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class EpsilonGreedyAgent:
    """Incremental epsilon-greedy action-value learner."""

    n_actions: int
    rng: np.random.Generator
    epsilon: float = 0.1
    step_size: float | None = None
    initial_value: float = 0.0
    estimates: np.ndarray = field(init=False, repr=False)
    counts: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate configuration and initialize estimates."""
        if self.n_actions <= 0:
            raise ValueError("n_actions must be positive")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError("epsilon must be between 0 and 1")
        if self.step_size is not None and not 0.0 < self.step_size <= 1.0:
            raise ValueError("step_size must be in (0, 1]")

        self.estimates = np.full(self.n_actions, self.initial_value, dtype=float)
        self.counts = np.zeros(self.n_actions, dtype=np.int64)

    def select_action(self) -> int:
        """Choose an action using epsilon-greedy exploration."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))

        return _random_argmax(self.estimates, self.rng)

    def update(self, action: int, reward: float) -> None:
        """Update the estimate for ``action`` using an incremental mean or alpha."""
        self.counts[action] += 1
        alpha = self.step_size
        if alpha is None:
            alpha = 1.0 / float(self.counts[action])

        self.estimates[action] += alpha * (reward - self.estimates[action])


@dataclass(slots=True)
class UCBAgent:
    """Upper-confidence-bound action-value learner."""

    n_actions: int
    rng: np.random.Generator
    c: float = 2.0
    step_size: float | None = None
    estimates: np.ndarray = field(init=False, repr=False)
    counts: np.ndarray = field(init=False, repr=False)
    time_step: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        """Validate configuration and initialize estimates."""
        if self.n_actions <= 0:
            raise ValueError("n_actions must be positive")
        if self.c < 0.0:
            raise ValueError("c must be non-negative")
        if self.step_size is not None and not 0.0 < self.step_size <= 1.0:
            raise ValueError("step_size must be in (0, 1]")

        self.estimates = np.zeros(self.n_actions, dtype=float)
        self.counts = np.zeros(self.n_actions, dtype=np.int64)

    def select_action(self) -> int:
        """Choose the action with the largest upper confidence bound."""
        untried = np.flatnonzero(self.counts == 0)
        if untried.size:
            return int(self.rng.choice(untried))

        confidence = self.c * np.sqrt(np.log(self.time_step + 1) / self.counts)
        return _random_argmax(self.estimates + confidence, self.rng)

    def update(self, action: int, reward: float) -> None:
        """Update one action-value estimate."""
        self.time_step += 1
        self.counts[action] += 1
        alpha = self.step_size
        if alpha is None:
            alpha = 1.0 / float(self.counts[action])

        self.estimates[action] += alpha * (reward - self.estimates[action])


@dataclass(slots=True)
class GradientBanditAgent:
    """Gradient bandit with a softmax preference policy and reward baseline."""

    n_actions: int
    rng: np.random.Generator
    step_size: float = 0.1
    use_baseline: bool = True
    preferences: np.ndarray = field(init=False, repr=False)
    average_reward: float = field(default=0.0, init=False)
    time_step: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        """Validate configuration and initialize action preferences."""
        if self.n_actions <= 0:
            raise ValueError("n_actions must be positive")
        if self.step_size <= 0.0:
            raise ValueError("step_size must be positive")

        self.preferences = np.zeros(self.n_actions, dtype=float)

    def policy(self) -> np.ndarray:
        """Return the current softmax policy."""
        centered = self.preferences - np.max(self.preferences)
        exp_preferences = np.exp(centered)
        return exp_preferences / np.sum(exp_preferences)

    def select_action(self) -> int:
        """Sample an action from the current softmax policy."""
        return int(self.rng.choice(self.n_actions, p=self.policy()))

    def update(self, action: int, reward: float) -> None:
        """Apply one stochastic gradient-ascent update to the preferences."""
        policy = self.policy()
        baseline = self.average_reward if self.use_baseline else 0.0
        advantage = reward - baseline

        self.preferences -= self.step_size * advantage * policy
        self.preferences[action] += self.step_size * advantage

        self.time_step += 1
        self.average_reward += (reward - self.average_reward) / self.time_step


def _random_argmax(values: np.ndarray, rng: np.random.Generator) -> int:
    """Return an argmax, breaking ties uniformly at random."""
    maxima = np.flatnonzero(values == np.max(values))
    return int(rng.choice(maxima))
