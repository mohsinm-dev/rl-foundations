"""Tests for dynamic-programming control methods."""

import numpy as np

from rl_foundations.mdp.dynamic_programming import policy_iteration, value_iteration
from rl_foundations.mdp.gridworld import Gridworld


_EXPECTED_OPTIMAL_VALUES = np.asarray(
    [
        0.0,
        -1.0,
        -2.0,
        -3.0,
        -1.0,
        -2.0,
        -3.0,
        -2.0,
        -2.0,
        -3.0,
        -2.0,
        -1.0,
        -3.0,
        -2.0,
        -1.0,
        0.0,
    ]
)


def test_value_iteration_finds_optimal_gridworld_values() -> None:
    """Bellman optimality backups should recover shortest-path values."""
    env = Gridworld()

    result = value_iteration(env, gamma=1.0, theta=1e-12)

    assert np.allclose(result.values, _EXPECTED_OPTIMAL_VALUES)
    assert result.residuals[-1] < 1e-12


def test_policy_iteration_matches_value_iteration() -> None:
    """Policy and value iteration should agree on the optimal value function."""
    env = Gridworld()

    policy_result = policy_iteration(env, gamma=1.0, theta=1e-12)
    value_result = value_iteration(env, gamma=1.0, theta=1e-12)

    assert np.allclose(policy_result.values, value_result.values)
    assert np.allclose(policy_result.policy.sum(axis=1), 1.0)
