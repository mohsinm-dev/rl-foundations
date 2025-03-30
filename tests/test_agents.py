"""Tests for bandit agents."""

import numpy as np

from rl_foundations.bandits.agents import EpsilonGreedyAgent, GradientBanditAgent, UCBAgent


def test_sample_average_update_matches_arithmetic_mean() -> None:
    """Sample-average estimates should equal the mean observed reward."""
    agent = EpsilonGreedyAgent(n_actions=2, rng=np.random.default_rng(0), epsilon=0.0)

    agent.update(0, 2.0)
    agent.update(0, 4.0)

    assert agent.estimates[0] == 3.0


def test_constant_step_size_update_uses_fixed_alpha() -> None:
    """A configured step size should replace the sample-average schedule."""
    agent = EpsilonGreedyAgent(
        n_actions=2,
        rng=np.random.default_rng(0),
        epsilon=0.0,
        step_size=0.5,
    )

    agent.update(0, 2.0)
    agent.update(0, 4.0)

    assert agent.estimates[0] == 2.5


def test_ucb_tries_every_action_before_reusing_one() -> None:
    """UCB should visit each unseen action once before applying its bound."""
    agent = UCBAgent(n_actions=4, rng=np.random.default_rng(0))
    selected: set[int] = set()

    for _ in range(4):
        action = agent.select_action()
        selected.add(action)
        agent.update(action, 0.0)

    assert selected == {0, 1, 2, 3}


def test_gradient_policy_is_valid_probability_distribution() -> None:
    """Softmax preferences should produce probabilities summing to one."""
    agent = GradientBanditAgent(n_actions=3, rng=np.random.default_rng(0))
    agent.preferences[:] = np.array([1.0, -1.0, 0.5])

    policy = agent.policy()

    assert np.all(policy > 0.0)
    assert np.isclose(policy.sum(), 1.0)
