"""Semi-gradient SARSA with sparse tile-coded action values."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_foundations.approximation.mountain_car import MountainCar
from rl_foundations.approximation.tile_coding import TileCoder


@dataclass(frozen=True, slots=True)
class SemiGradientControlResult:
    """Learned linear weights and episode lengths."""

    weights: np.ndarray
    episode_steps: np.ndarray


def semi_gradient_sarsa(
    env: MountainCar,
    tile_coder: TileCoder,
    *,
    episodes: int,
    alpha: float = 0.3,
    epsilon: float = 0.0,
    gamma: float = 1.0,
    seed: int = 0,
    max_steps: int = 10_000,
) -> SemiGradientControlResult:
    """Learn Mountain Car control with one-step semi-gradient SARSA."""
    _validate_parameters(env, tile_coder, episodes, alpha, epsilon, gamma, max_steps)
    rng = np.random.default_rng(seed)
    weights = np.zeros(tile_coder.n_features, dtype=float)
    episode_steps = np.empty(episodes, dtype=np.int64)
    step_size = alpha / tile_coder.n_tilings

    for episode_index in range(episodes):
        position, velocity = env.start_state()
        action = epsilon_greedy_action(weights, tile_coder, position, velocity, epsilon, rng)

        for step_index in range(1, max_steps + 1):
            active = tile_coder.active_indices(position, velocity, action)
            value = float(weights[active].sum())
            next_position, next_velocity, reward, terminal = env.step(position, velocity, action)

            if terminal:
                td_error = reward - value
                weights[active] += step_size * td_error
                episode_steps[episode_index] = step_index
                break

            next_action = epsilon_greedy_action(
                weights,
                tile_coder,
                next_position,
                next_velocity,
                epsilon,
                rng,
            )
            next_active = tile_coder.active_indices(next_position, next_velocity, next_action)
            target = reward + gamma * float(weights[next_active].sum())
            weights[active] += step_size * (target - value)
            position = next_position
            velocity = next_velocity
            action = next_action
        else:
            raise RuntimeError(f"episode did not terminate after {max_steps} steps")

    return SemiGradientControlResult(weights=weights, episode_steps=episode_steps)


def epsilon_greedy_action(
    weights: np.ndarray,
    tile_coder: TileCoder,
    position: float,
    velocity: float,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    """Select an epsilon-greedy action from tile-coded action values."""
    if weights.shape != (tile_coder.n_features,):
        raise ValueError(f"weights must have shape {(tile_coder.n_features,)}")
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be in [0, 1]")

    if rng.random() < epsilon:
        return int(rng.integers(tile_coder.n_actions))

    action_values = np.asarray(
        [
            weights[tile_coder.active_indices(position, velocity, action)].sum()
            for action in range(tile_coder.n_actions)
        ],
        dtype=float,
    )
    best_actions = np.flatnonzero(np.isclose(action_values, action_values.max()))
    return int(rng.choice(best_actions))


def _validate_parameters(
    env: MountainCar,
    tile_coder: TileCoder,
    episodes: int,
    alpha: float,
    epsilon: float,
    gamma: float,
    max_steps: int,
) -> None:
    """Validate semi-gradient SARSA parameters and feature bounds."""
    if tile_coder.n_actions != env.n_actions:
        raise ValueError("tile coder action count must match the environment")
    if tile_coder.position_range != (env.min_position, env.max_position):
        raise ValueError("tile coder position range must match the environment")
    if tile_coder.velocity_range != (-env.max_speed, env.max_speed):
        raise ValueError("tile coder velocity range must match the environment")
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be in [0, 1]")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
