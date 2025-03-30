"""Reusable experiment runner for bandit agents."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import typing

import numpy as np

from rl_foundations.bandits.environment import GaussianBandit


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    """Mean metrics aggregated over independent bandit runs."""

    mean_reward: np.ndarray
    optimal_action_rate: np.ndarray


class BanditAgent(typing.Protocol):
    """Minimal interface required by the experiment runner."""

    def select_action(self) -> int:
        """Choose the next action."""
        ...

    def update(self, action: int, reward: float) -> None:
        """Update the learner from one observed reward."""
        ...


AgentFactory = Callable[[np.random.Generator], BanditAgent]


def run_bandit_experiment(
    agent_factory: AgentFactory,
    *,
    runs: int,
    steps: int,
    seed: int,
    n_actions: int = 10,
    drift_std: float = 0.0,
    initial_std: float = 1.0,
) -> ExperimentResult:
    """Evaluate an agent over independent Gaussian bandit runs."""
    if runs <= 0:
        raise ValueError("runs must be positive")
    if steps <= 0:
        raise ValueError("steps must be positive")

    reward_sums = np.zeros(steps, dtype=float)
    optimal_action_sums = np.zeros(steps, dtype=float)
    seed_sequence = np.random.SeedSequence(seed)

    for run_sequence in seed_sequence.spawn(runs):
        environment_sequence, agent_sequence = run_sequence.spawn(2)
        environment = GaussianBandit(
            n_actions=n_actions,
            rng=np.random.default_rng(environment_sequence),
            drift_std=drift_std,
            initial_std=initial_std,
        )
        agent = agent_factory(np.random.default_rng(agent_sequence))

        for step in range(steps):
            action = agent.select_action()
            was_optimal = action == environment.optimal_action
            reward = environment.step(action)
            agent.update(action, reward)

            reward_sums[step] += reward
            optimal_action_sums[step] += float(was_optimal)

    return ExperimentResult(
        mean_reward=reward_sums / runs,
        optimal_action_rate=optimal_action_sums / runs,
    )
