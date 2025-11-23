"""Tests for tile-coded semi-gradient SARSA."""

import numpy as np

from rl_foundations.approximation.mountain_car import MountainCar
from rl_foundations.approximation.semi_gradient_control import semi_gradient_sarsa
from rl_foundations.approximation.tile_coding import TileCoder


def _tile_coder(env: MountainCar) -> TileCoder:
    """Construct the standard test tile coder."""
    return TileCoder(
        position_range=(env.min_position, env.max_position),
        velocity_range=(-env.max_speed, env.max_speed),
        n_actions=env.n_actions,
    )


def test_tile_coder_activates_one_distinct_feature_per_tiling() -> None:
    """Sparse coding should activate exactly one action-specific tile per tiling."""
    env = MountainCar()
    coder = _tile_coder(env)

    indices = coder.active_indices(-0.5, 0.0, 2)

    assert len(indices) == coder.n_tilings
    assert len(np.unique(indices)) == coder.n_tilings
    assert np.all(indices >= 0)
    assert np.all(indices < coder.n_features)


def test_mountain_car_left_wall_resets_negative_velocity() -> None:
    """The car should not keep moving left after hitting the position boundary."""
    env = MountainCar()

    position, velocity, reward, terminal = env.step(env.min_position, -0.01, 0)

    assert position == env.min_position
    assert velocity == 0.0
    assert reward == -1.0
    assert terminal is False


def test_semi_gradient_sarsa_improves_mountain_car_episode_length() -> None:
    """Tile-coded control should solve the hill more quickly after training."""
    env = MountainCar()
    coder = _tile_coder(env)
    result = semi_gradient_sarsa(env, coder, episodes=120, alpha=0.3, seed=3)

    assert result.episode_steps[-20:].mean() < result.episode_steps[:20].mean()
    assert result.episode_steps[-20:].mean() < 500
    assert np.all(np.isfinite(result.weights))
