"""Tests for the bandit experiment runner."""

import numpy as np

from rl_foundations.bandits.agents import EpsilonGreedyAgent
from rl_foundations.bandits.experiment import run_bandit_experiment


def test_experiment_is_reproducible_for_fixed_seed() -> None:
    """Identical experiment seeds should produce identical aggregate curves."""

    def factory(rng: np.random.Generator) -> EpsilonGreedyAgent:
        return EpsilonGreedyAgent(n_actions=10, rng=rng, epsilon=0.1)

    first = run_bandit_experiment(factory, runs=5, steps=20, seed=7)
    second = run_bandit_experiment(factory, runs=5, steps=20, seed=7)

    np.testing.assert_array_equal(first.mean_reward, second.mean_reward)
    np.testing.assert_array_equal(first.optimal_action_rate, second.optimal_action_rate)
