"""Tests for Gaussian bandit environments."""

import numpy as np
import pytest

from rl_foundations.bandits.environment import GaussianBandit


def test_stationary_bandit_keeps_action_values_fixed() -> None:
    """A zero-drift bandit should not change its latent action values."""
    bandit = GaussianBandit(n_actions=4, rng=np.random.default_rng(0))
    original = bandit.action_values.copy()

    bandit.step(0)

    np.testing.assert_array_equal(bandit.action_values, original)


def test_drifting_bandit_changes_action_values() -> None:
    """A positive-drift bandit should update its latent values after a step."""
    bandit = GaussianBandit(
        n_actions=4,
        rng=np.random.default_rng(0),
        drift_std=0.1,
    )
    original = bandit.action_values.copy()

    bandit.step(0)

    assert not np.array_equal(bandit.action_values, original)


def test_invalid_action_raises() -> None:
    """Out-of-range actions should be rejected."""
    bandit = GaussianBandit(n_actions=2, rng=np.random.default_rng(0))

    with pytest.raises(ValueError, match="action must be"):
        bandit.step(2)
