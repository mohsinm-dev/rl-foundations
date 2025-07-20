"""Tabular one-step TD control with SARSA and Q-learning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_foundations.temporal_difference.cliff_walking import CliffWalking


@dataclass(frozen=True, slots=True)
class TDControlResult:
    """Learned action values and undiscounted returns from each episode."""

    q_values: np.ndarray
    episode_returns: np.ndarray


def sarsa(
    env: CliffWalking,
    *,
    episodes: int,
    alpha: float = 0.5,
    epsilon: float = 0.1,
    gamma: float = 1.0,
    seed: int = 0,
    max_steps: int = 100_000,
) -> TDControlResult:
    """Learn action values with on-policy one-step SARSA."""
    _validate_parameters(episodes, alpha, epsilon, gamma, max_steps)
    rng = np.random.default_rng(seed)
    q_values = np.zeros((env.n_states, env.n_actions), dtype=float)
    returns = np.empty(episodes, dtype=float)

    for episode_index in range(episodes):
        state = env.start_state
        action = epsilon_greedy_action(q_values, state, epsilon, rng)
        episode_return = 0.0

        for _ in range(max_steps):
            next_state, reward, terminal = env.step(state, action)
            episode_return += reward

            if terminal:
                q_values[state, action] += alpha * (reward - q_values[state, action])
                break

            next_action = epsilon_greedy_action(q_values, next_state, epsilon, rng)
            target = reward + gamma * q_values[next_state, next_action]
            q_values[state, action] += alpha * (target - q_values[state, action])
            state = next_state
            action = next_action
        else:
            raise RuntimeError(f"episode did not terminate after {max_steps} steps")

        returns[episode_index] = episode_return

    return TDControlResult(q_values=q_values, episode_returns=returns)


def q_learning(
    env: CliffWalking,
    *,
    episodes: int,
    alpha: float = 0.5,
    epsilon: float = 0.1,
    gamma: float = 1.0,
    seed: int = 0,
    max_steps: int = 100_000,
) -> TDControlResult:
    """Learn action values with off-policy one-step Q-learning."""
    _validate_parameters(episodes, alpha, epsilon, gamma, max_steps)
    rng = np.random.default_rng(seed)
    q_values = np.zeros((env.n_states, env.n_actions), dtype=float)
    returns = np.empty(episodes, dtype=float)

    for episode_index in range(episodes):
        state = env.start_state
        episode_return = 0.0

        for _ in range(max_steps):
            action = epsilon_greedy_action(q_values, state, epsilon, rng)
            next_state, reward, terminal = env.step(state, action)
            episode_return += reward

            next_value = 0.0 if terminal else float(np.max(q_values[next_state]))
            target = reward + gamma * next_value
            q_values[state, action] += alpha * (target - q_values[state, action])

            if terminal:
                break

            state = next_state
        else:
            raise RuntimeError(f"episode did not terminate after {max_steps} steps")

        returns[episode_index] = episode_return

    return TDControlResult(q_values=q_values, episode_returns=returns)


def epsilon_greedy_action(
    q_values: np.ndarray,
    state: int,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    """Select an epsilon-greedy action with random tie breaking."""
    if q_values.ndim != 2:
        raise ValueError("q_values must be a two-dimensional array")
    if state < 0 or state >= q_values.shape[0]:
        raise ValueError(f"state must be in [0, {q_values.shape[0]})")
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be in [0, 1]")

    if rng.random() < epsilon:
        return int(rng.integers(q_values.shape[1]))

    best_actions = np.flatnonzero(np.isclose(q_values[state], np.max(q_values[state])))
    return int(rng.choice(best_actions))


def greedy_episode(
    env: CliffWalking,
    q_values: np.ndarray,
    *,
    max_steps: int = 1_000,
) -> tuple[int, ...]:
    """Return states visited by a deterministic greedy rollout.

    Ties are resolved by the first maximum action so the rollout is reproducible.
    """
    if q_values.shape != (env.n_states, env.n_actions):
        raise ValueError(f"q_values must have shape {(env.n_states, env.n_actions)}")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")

    state = env.start_state
    states = [state]

    for _ in range(max_steps):
        action = int(np.argmax(q_values[state]))
        next_state, _, terminal = env.step(state, action)
        states.append(next_state)

        if terminal:
            return tuple(states)

        state = next_state

    raise RuntimeError(f"greedy rollout did not terminate after {max_steps} steps")


def _validate_parameters(
    episodes: int,
    alpha: float,
    epsilon: float,
    gamma: float,
    max_steps: int,
) -> None:
    """Validate common TD-control hyperparameters."""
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
