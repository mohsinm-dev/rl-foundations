"""Tests for n-step SARSA control."""

import numpy as np

from rl_foundations.temporal_difference.cliff_walking import CliffWalking
from rl_foundations.temporal_difference.control import greedy_episode, sarsa
from rl_foundations.temporal_difference.n_step_control import n_step_sarsa


def test_one_step_sarsa_matches_existing_implementation() -> None:
    """n=1 should reduce exactly to one-step SARSA."""
    env = CliffWalking()

    one_step = sarsa(env, episodes=100, alpha=0.5, epsilon=0.1, seed=8)
    n_step = n_step_sarsa(
        env,
        episodes=100,
        n=1,
        alpha=0.5,
        epsilon=0.1,
        seed=8,
    )

    assert np.allclose(n_step.q_values, one_step.q_values)
    assert np.allclose(n_step.episode_returns, one_step.episode_returns)


def test_n_step_sarsa_learns_goal_reaching_policy() -> None:
    """Repeated four-step SARSA updates should learn a terminating greedy path."""
    env = CliffWalking()

    result = n_step_sarsa(
        env,
        episodes=500,
        n=4,
        alpha=0.3,
        epsilon=0.1,
        seed=4,
    )
    path = greedy_episode(env, result.q_values)

    assert path[0] == env.start_state
    assert path[-1] == env.goal_state
    assert result.episode_returns[-50:].mean() > result.episode_returns[:50].mean()


def test_n_step_sarsa_rejects_zero_horizon() -> None:
    """The action-value backup horizon must be positive."""
    env = CliffWalking()

    try:
        n_step_sarsa(env, episodes=1, n=0)
    except ValueError as exc:
        assert str(exc) == "n must be positive"
    else:
        raise AssertionError("expected ValueError")
