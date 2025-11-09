"""Tests for linear semi-gradient TD prediction."""

import numpy as np

from rl_foundations.approximation.linear_prediction import (
    one_hot_features,
    semi_gradient_td_prediction,
    state_aggregation_features,
)
from rl_foundations.temporal_difference.prediction import td0_prediction
from rl_foundations.temporal_difference.random_walk import RandomWalk


def test_state_aggregation_assigns_one_feature_per_state() -> None:
    """Every non-terminal state should belong to exactly one group."""
    features = state_aggregation_features(10, 3)

    assert features.shape == (12, 3)
    assert np.allclose(features[1:11].sum(axis=1), 1.0)
    assert np.allclose(features[[0, 11]], 0.0)


def test_one_hot_semi_gradient_td_matches_tabular_td0() -> None:
    """Linear TD with one-hot features should reduce exactly to tabular TD(0)."""
    env = RandomWalk(n_states=5)
    features = one_hot_features(env.n_states)
    initial_weights = np.full(env.n_states, 0.5)

    linear = semi_gradient_td_prediction(
        env,
        features,
        episodes=50,
        alpha=0.1,
        initial_weights=initial_weights,
        seed=7,
    )
    tabular = td0_prediction(env, episodes=50, alpha=0.1, seed=7)

    assert np.array_equal(linear.values, tabular.values)


def test_state_aggregation_learns_a_monotone_random_walk_value_function() -> None:
    """Coarse features should still learn larger values toward the right terminal."""
    env = RandomWalk(n_states=19)
    features = state_aggregation_features(env.n_states, 5)
    result = semi_gradient_td_prediction(env, features, episodes=500, alpha=0.03, seed=2)

    group_values = result.weights
    assert np.all(np.diff(group_values) > 0.0)
    assert np.all(np.isfinite(result.values))
