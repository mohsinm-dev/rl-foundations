"""On-policy n-step SARSA for finite episodic control tasks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_foundations.temporal_difference.cliff_walking import CliffWalking
from rl_foundations.temporal_difference.control import epsilon_greedy_action


@dataclass(frozen=True, slots=True)
class NStepControlResult:
    """Learned action values and undiscounted returns from each episode."""

    q_values: np.ndarray
    episode_returns: np.ndarray


def n_step_sarsa(
    env: CliffWalking,
    *,
    episodes: int,
    n: int,
    alpha: float = 0.5,
    epsilon: float = 0.1,
    gamma: float = 1.0,
    seed: int = 0,
    max_steps: int = 100_000,
) -> NStepControlResult:
    """Learn action values with on-policy n-step SARSA."""
    _validate_parameters(episodes, n, alpha, epsilon, gamma, max_steps)

    rng = np.random.default_rng(seed)
    q_values = np.zeros((env.n_states, env.n_actions), dtype=float)
    episode_returns = np.empty(episodes, dtype=float)

    for episode_index in range(episodes):
        states = [env.start_state]
        actions = [epsilon_greedy_action(q_values, env.start_state, epsilon, rng)]
        rewards = [0.0]
        terminal_time: int | None = None
        time = 0
        episode_return = 0.0

        while True:
            if terminal_time is None or time < terminal_time:
                next_state, reward, terminal = env.step(states[time], actions[time])
                states.append(next_state)
                rewards.append(reward)
                episode_return += reward

                if terminal:
                    terminal_time = time + 1
                else:
                    actions.append(
                        epsilon_greedy_action(q_values, next_state, epsilon, rng)
                    )

            update_time = time - n + 1
            if update_time >= 0:
                return_value = _n_step_action_return(
                    states,
                    actions,
                    rewards,
                    q_values,
                    update_time=update_time,
                    n=n,
                    gamma=gamma,
                    terminal_time=terminal_time,
                )
                state = states[update_time]
                action = actions[update_time]
                q_values[state, action] += alpha * (
                    return_value - q_values[state, action]
                )

            if terminal_time is not None and update_time == terminal_time - 1:
                break

            time += 1
            if time >= max_steps and terminal_time is None:
                raise RuntimeError(f"episode did not terminate after {max_steps} steps")

        episode_returns[episode_index] = episode_return

    return NStepControlResult(
        q_values=q_values,
        episode_returns=episode_returns,
    )


def _n_step_action_return(
    states: list[int],
    actions: list[int],
    rewards: list[float],
    q_values: np.ndarray,
    *,
    update_time: int,
    n: int,
    gamma: float,
    terminal_time: int | None,
) -> float:
    """Compute the n-step SARSA target for one pending state-action update."""
    horizon = update_time + n
    if terminal_time is not None:
        horizon = min(horizon, terminal_time)

    return_value = 0.0
    discount = 1.0

    for reward_index in range(update_time + 1, horizon + 1):
        return_value += discount * rewards[reward_index]
        discount *= gamma

    if terminal_time is None or update_time + n < terminal_time:
        bootstrap_state = states[update_time + n]
        bootstrap_action = actions[update_time + n]
        return_value += discount * q_values[bootstrap_state, bootstrap_action]

    return float(return_value)


def _validate_parameters(
    episodes: int,
    n: int,
    alpha: float,
    epsilon: float,
    gamma: float,
    max_steps: int,
) -> None:
    """Validate common n-step SARSA parameters."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be in [0, 1]")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
