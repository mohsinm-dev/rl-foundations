"""Temporal-difference prediction with accumulating eligibility traces."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_foundations.temporal_difference.random_walk import RandomWalk


@dataclass(frozen=True, slots=True)
class TracePredictionResult:
    """Learned values together with per-episode value snapshots."""

    values: np.ndarray
    history: np.ndarray


def td_lambda_prediction(
    env: RandomWalk,
    *,
    episodes: int,
    alpha: float = 0.1,
    trace_decay: float = 0.8,
    gamma: float = 1.0,
    initial_value: float = 0.5,
    seed: int = 0,
) -> TracePredictionResult:
    """Estimate state values with backward-view TD(lambda).

    The implementation uses accumulating traces. Each visited state receives a
    unit increment to its eligibility, and all traces decay by ``gamma * lambda``
    after every transition.
    """
    _validate_parameters(episodes, alpha, trace_decay, gamma)

    rng = np.random.default_rng(seed)
    values = np.zeros(env.n_states + 2, dtype=float)
    values[1 : env.n_states + 1] = initial_value
    history = np.empty((episodes + 1, env.n_states), dtype=float)
    history[0] = values[1 : env.n_states + 1]

    for episode_index in range(episodes):
        eligibilities = np.zeros_like(values)
        state = env.start_state

        while True:
            next_state, reward, terminal = env.step(state, rng)
            next_value = 0.0 if terminal else values[next_state]
            td_error = reward + gamma * next_value - values[state]

            eligibilities[state] += 1.0
            values += alpha * td_error * eligibilities
            eligibilities *= gamma * trace_decay

            if terminal:
                break

            state = next_state

        history[episode_index + 1] = values[1 : env.n_states + 1]

    return TracePredictionResult(
        values=values[1 : env.n_states + 1].copy(),
        history=history,
    )


def _validate_parameters(
    episodes: int,
    alpha: float,
    trace_decay: float,
    gamma: float,
) -> None:
    """Validate backward-view TD(lambda) parameters."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    if not 0.0 <= trace_decay <= 1.0:
        raise ValueError("trace_decay must be in [0, 1]")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
