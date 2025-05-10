"""Tests for iterative policy evaluation."""

import numpy as np

from rl_foundations.mdp.dynamic_programming import policy_evaluation
from rl_foundations.mdp.gridworld import Gridworld
from rl_foundations.mdp.policies import uniform_random_policy


def test_uniform_random_policy_matches_textbook_gridworld_values() -> None:
    """Policy evaluation should recover the Chapter 4 random-policy values."""
    env = Gridworld()
    policy = uniform_random_policy(env.n_states, env.n_actions)

    result = policy_evaluation(env, policy, gamma=1.0, theta=1e-12)

    expected = np.asarray(
        [
            0.0,
            -14.0,
            -20.0,
            -22.0,
            -14.0,
            -18.0,
            -20.0,
            -20.0,
            -20.0,
            -20.0,
            -18.0,
            -14.0,
            -22.0,
            -20.0,
            -14.0,
            0.0,
        ]
    )

    assert np.allclose(result.values, expected, atol=1e-8)
    assert result.sweeps > 1
    assert result.residuals[-1] < 1e-12


def test_policy_evaluation_keeps_terminal_values_zero() -> None:
    """Absorbing terminal states should remain at zero value."""
    env = Gridworld()
    policy = uniform_random_policy(env.n_states, env.n_actions)

    result = policy_evaluation(env, policy)

    assert np.all(result.values[list(env.terminal_states)] == 0.0)
