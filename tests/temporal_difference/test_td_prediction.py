"""Tests for one-step temporal-difference prediction."""

import numpy as np

from rl_foundations.temporal_difference.prediction import root_mean_square_error, td0_prediction
from rl_foundations.temporal_difference.random_walk import RandomWalk


def test_random_walk_true_values_are_linear() -> None:
    """The equiprobable five-state walk has analytically linear state values."""
    env = RandomWalk()

    assert np.allclose(env.true_values, np.asarray([1, 2, 3, 4, 5]) / 6)


def test_td0_moves_values_toward_random_walk_solution() -> None:
    """Repeated TD updates should improve substantially over initialization."""
    env = RandomWalk()
    initial_values = np.full(env.n_states, 0.5)
    initial_error = root_mean_square_error(initial_values, env.true_values)

    result = td0_prediction(env, episodes=200, alpha=0.1, seed=3)
    learned_error = root_mean_square_error(result.values, env.true_values)

    assert learned_error < initial_error
    assert learned_error < 0.12


def test_td0_history_contains_initial_and_final_estimates() -> None:
    """History should include the initialization plus one snapshot per episode."""
    env = RandomWalk()

    result = td0_prediction(env, episodes=7, alpha=0.1, seed=1)

    assert result.history.shape == (8, env.n_states)
    assert np.allclose(result.history[0], 0.5)
    assert np.allclose(result.history[-1], result.values)
