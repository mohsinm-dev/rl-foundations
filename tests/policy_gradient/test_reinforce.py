"""Tests for REINFORCE on the short-corridor task."""

import numpy as np

from rl_foundations.policy_gradient.reinforce import (
    expected_return,
    reinforce,
    reinforce_with_baseline,
    softmax_policy,
)
from rl_foundations.policy_gradient.short_corridor import ShortCorridor


def test_short_corridor_reverses_actions_in_the_middle_state() -> None:
    """Right should move left in the corridor's reversed state."""
    env = ShortCorridor()

    next_state, reward, terminal = env.step(env.reversed_state, 1)

    assert next_state == 0
    assert reward == -1.0
    assert terminal is False


def test_softmax_policy_is_a_probability_distribution() -> None:
    """Softmax preferences should remain normalized and strictly positive."""
    probabilities = softmax_policy(np.asarray([-2.0, 3.0]))

    assert np.isclose(probabilities.sum(), 1.0)
    assert np.all(probabilities > 0.0)
    assert probabilities[1] > probabilities[0]


def test_exact_short_corridor_return_is_best_near_stochastic_optimum() -> None:
    """A mixed policy should outperform both the initial and near-greedy policies."""
    assert expected_return(0.586) > expected_return(0.5)
    assert expected_return(0.586) > expected_return(0.9)


def test_reinforce_moves_policy_toward_the_stochastic_optimum() -> None:
    """Plain REINFORCE should improve the exact value of its learned policy."""
    env = ShortCorridor()
    result = reinforce(env, episodes=2_000, alpha=1e-4, seed=4)
    learned_probability = result.right_action_probabilities[-1]

    assert expected_return(learned_probability) > expected_return(0.5)
    assert 0.53 < learned_probability < 0.7
    assert np.all(np.isfinite(result.preferences))


def test_reinforce_with_baseline_learns_a_useful_stochastic_policy() -> None:
    """The state-value baseline should preserve the same policy objective."""
    env = ShortCorridor()
    result = reinforce_with_baseline(env, episodes=1_500, seed=5)
    learned_probability = result.right_action_probabilities[-1]

    assert expected_return(learned_probability) > expected_return(0.5)
    assert 0.53 < learned_probability < 0.7
    assert np.all(np.isfinite(result.preferences))
