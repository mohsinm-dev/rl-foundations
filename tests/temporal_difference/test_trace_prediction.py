"""Tests for TD(lambda) prediction with eligibility traces."""

import numpy as np

from rl_foundations.temporal_difference.prediction import td0_prediction
from rl_foundations.temporal_difference.random_walk import RandomWalk
from rl_foundations.temporal_difference.trace_prediction import td_lambda_prediction


def test_zero_lambda_matches_td0() -> None:
    """A zero trace-decay parameter should reduce exactly to TD(0)."""
    env = RandomWalk()

    td0 = td0_prediction(env, episodes=30, alpha=0.1, seed=9)
    traced = td_lambda_prediction(
        env,
        episodes=30,
        alpha=0.1,
        trace_decay=0.0,
        seed=9,
    )

    assert np.allclose(traced.values, td0.values)
    assert np.allclose(traced.history, td0.history)


def test_td_lambda_reduces_random_walk_error() -> None:
    """Eligibility-trace updates should improve the 19-state value estimates."""
    env = RandomWalk(n_states=19)

    result = td_lambda_prediction(
        env,
        episodes=20,
        alpha=0.08,
        trace_decay=0.8,
        seed=3,
    )

    initial_error = np.sqrt(np.mean(np.square(result.history[0] - env.true_values)))
    final_error = np.sqrt(np.mean(np.square(result.values - env.true_values)))

    assert final_error < initial_error


def test_td_lambda_rejects_invalid_trace_decay() -> None:
    """Lambda must remain a convex weighting parameter."""
    env = RandomWalk()

    try:
        td_lambda_prediction(env, episodes=1, trace_decay=1.1)
    except ValueError as exc:
        assert str(exc) == "trace_decay must be in [0, 1]"
    else:
        raise AssertionError("expected ValueError")
