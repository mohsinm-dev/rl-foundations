"""Tests for SARSA(lambda) control with eligibility traces."""

import numpy as np

from rl_foundations.temporal_difference.cliff_walking import CliffWalking
from rl_foundations.temporal_difference.control import greedy_episode, sarsa
from rl_foundations.temporal_difference.trace_control import sarsa_lambda


def test_zero_lambda_matches_one_step_sarsa() -> None:
    """A zero trace-decay parameter should reduce exactly to SARSA."""
    env = CliffWalking()

    one_step = sarsa(env, episodes=120, alpha=0.1, epsilon=0.1, seed=6)
    traced = sarsa_lambda(
        env,
        episodes=120,
        alpha=0.1,
        epsilon=0.1,
        trace_decay=0.0,
        seed=6,
    )

    assert np.allclose(traced.q_values, one_step.q_values)
    assert np.allclose(traced.episode_returns, one_step.episode_returns)


def test_sarsa_lambda_learns_goal_reaching_policy() -> None:
    """Repeated trace updates should learn a terminating Cliff Walking path."""
    env = CliffWalking()

    result = sarsa_lambda(
        env,
        episodes=500,
        alpha=0.1,
        epsilon=0.1,
        trace_decay=0.8,
        seed=5,
    )
    path = greedy_episode(env, result.q_values)

    assert path[0] == env.start_state
    assert path[-1] == env.goal_state
    assert result.episode_returns[-50:].mean() > result.episode_returns[:50].mean()


def test_sarsa_lambda_rejects_invalid_trace_decay() -> None:
    """Control traces require lambda between zero and one."""
    env = CliffWalking()

    try:
        sarsa_lambda(env, episodes=1, trace_decay=-0.1)
    except ValueError as exc:
        assert str(exc) == "trace_decay must be in [0, 1]"
    else:
        raise AssertionError("expected ValueError")
