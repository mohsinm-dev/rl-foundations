"""n-step temporal-difference prediction for finite episodic tasks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_foundations.temporal_difference.random_walk import RandomWalk


@dataclass(frozen=True, slots=True)
class NStepPredictionResult:
    """Learned values together with per-episode value snapshots."""

    values: np.ndarray
    history: np.ndarray


def n_step_td_prediction(
    env: RandomWalk,
    *,
    episodes: int,
    n: int,
    alpha: float = 0.1,
    gamma: float = 1.0,
    initial_value: float = 0.5,
    seed: int = 0,
) -> NStepPredictionResult:
    """Estimate state values with the online n-step TD algorithm.

    An update is delayed until up to ``n`` rewards are available. If the
    episode continues beyond that horizon, the return bootstraps from the
    value estimate at ``S_(t+n)``.
    """
    _validate_parameters(episodes, n, alpha, gamma)

    rng = np.random.default_rng(seed)
    values = np.zeros(env.n_states + 2, dtype=float)
    values[1 : env.n_states + 1] = initial_value
    history = np.empty((episodes + 1, env.n_states), dtype=float)
    history[0] = values[1 : env.n_states + 1]

    for episode_index in range(episodes):
        states = [env.start_state]
        rewards = [0.0]
        terminal_time: int | None = None
        time = 0

        while True:
            if terminal_time is None or time < terminal_time:
                next_state, reward, terminal = env.step(states[time], rng)
                states.append(next_state)
                rewards.append(reward)

                if terminal:
                    terminal_time = time + 1

            update_time = time - n + 1
            if update_time >= 0:
                return_value = _n_step_return(
                    states,
                    rewards,
                    values,
                    update_time=update_time,
                    n=n,
                    gamma=gamma,
                    terminal_time=terminal_time,
                )
                state = states[update_time]
                values[state] += alpha * (return_value - values[state])

            if terminal_time is not None and update_time == terminal_time - 1:
                break

            time += 1

        history[episode_index + 1] = values[1 : env.n_states + 1]

    return NStepPredictionResult(
        values=values[1 : env.n_states + 1].copy(),
        history=history,
    )


def _n_step_return(
    states: list[int],
    rewards: list[float],
    values: np.ndarray,
    *,
    update_time: int,
    n: int,
    gamma: float,
    terminal_time: int | None,
) -> float:
    """Compute the truncated n-step return for one pending state update."""
    horizon = update_time + n
    if terminal_time is not None:
        horizon = min(horizon, terminal_time)

    return_value = 0.0
    discount = 1.0

    for reward_index in range(update_time + 1, horizon + 1):
        return_value += discount * rewards[reward_index]
        discount *= gamma

    if terminal_time is None or update_time + n < terminal_time:
        return_value += discount * values[states[update_time + n]]

    return float(return_value)


def _validate_parameters(episodes: int, n: int, alpha: float, gamma: float) -> None:
    """Validate common n-step prediction parameters."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
