"""Tests for n-step temporal-difference prediction."""

import numpy as np

from rl_foundations.temporal_difference.n_step_prediction import n_step_td_prediction
from rl_foundations.temporal_difference.prediction import td0_prediction
from rl_foundations.temporal_difference.random_walk import RandomWalk


def test_one_step_prediction_matches_td0() -> None:
    """n=1 should reduce exactly to the existing TD(0) implementation."""
    env = RandomWalk()

    td0 = td0_prediction(env, episodes=25, alpha=0.1, seed=7)
    n_step = n_step_td_prediction(env, episodes=25, n=1, alpha=0.1, seed=7)

    assert np.allclose(n_step.values, td0.values)
    assert np.allclose(n_step.history, td0.history)


def test_n_step_prediction_moves_toward_random_walk_values() -> None:
    """Repeated n-step updates should reduce error on the random walk."""
    env = RandomWalk(n_states=19)

    result = n_step_td_prediction(
        env,
        episodes=20,
        n=4,
        alpha=0.1,
        seed=3,
    )

    initial_error = np.sqrt(np.mean(np.square(result.history[0] - env.true_values)))
    final_error = np.sqrt(np.mean(np.square(result.values - env.true_values)))

    assert final_error < initial_error


def test_n_step_prediction_rejects_zero_horizon() -> None:
    """The backup horizon must contain at least one transition."""
    env = RandomWalk()

    try:
        n_step_td_prediction(env, episodes=1, n=0)
    except ValueError as exc:
        assert str(exc) == "n must be positive"
    else:
        raise AssertionError("expected ValueError")
