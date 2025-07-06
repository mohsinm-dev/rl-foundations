"""One-step temporal-difference prediction for finite episodic tasks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_foundations.temporal_difference.random_walk import RandomWalk


@dataclass(frozen=True, slots=True)
class TDPredictionResult:
    """Learned values together with per-episode value snapshots."""

    values: np.ndarray
    history: np.ndarray


def td0_prediction(
    env: RandomWalk,
    *,
    episodes: int,
    alpha: float = 0.1,
    gamma: float = 1.0,
    initial_value: float = 0.5,
    seed: int = 0,
) -> TDPredictionResult:
    """Estimate state values with one-step TD updates.

    Terminal values remain zero. Every transition updates the current state
    immediately using the observed reward and the estimate of the next state.
    """
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")

    rng = np.random.default_rng(seed)
    values = np.zeros(env.n_states + 2, dtype=float)
    values[1 : env.n_states + 1] = initial_value
    history = np.empty((episodes + 1, env.n_states), dtype=float)
    history[0] = values[1 : env.n_states + 1]

    for episode_index in range(episodes):
        state = env.start_state

        while True:
            next_state, reward, terminal = env.step(state, rng)
            next_value = 0.0 if terminal else values[next_state]
            td_error = reward + gamma * next_value - values[state]
            values[state] += alpha * td_error

            if terminal:
                break

            state = next_state

        history[episode_index + 1] = values[1 : env.n_states + 1]

    return TDPredictionResult(
        values=values[1 : env.n_states + 1].copy(),
        history=history,
    )


def root_mean_square_error(values: np.ndarray, targets: np.ndarray) -> float:
    """Return root mean square error between equally shaped value vectors."""
    if values.shape != targets.shape:
        raise ValueError("values and targets must have the same shape")
    if values.size == 0:
        raise ValueError("values must not be empty")

    return float(np.sqrt(np.mean(np.square(values - targets))))
