"""On-policy SARSA(lambda) control with accumulating eligibility traces."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_foundations.temporal_difference.cliff_walking import CliffWalking
from rl_foundations.temporal_difference.control import epsilon_greedy_action


@dataclass(frozen=True, slots=True)
class TraceControlResult:
    """Learned action values and undiscounted returns from each episode."""

    q_values: np.ndarray
    episode_returns: np.ndarray


def sarsa_lambda(
    env: CliffWalking,
    *,
    episodes: int,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    trace_decay: float = 0.8,
    gamma: float = 1.0,
    seed: int = 0,
    max_steps: int = 100_000,
) -> TraceControlResult:
    """Learn action values with backward-view SARSA(lambda).

    State-action eligibilities accumulate on visits and decay after every
    transition. The TD error is the ordinary one-step SARSA error, but it is
    applied to all state-action pairs that still carry eligibility.
    """
    _validate_parameters(
        episodes,
        alpha,
        epsilon,
        trace_decay,
        gamma,
        max_steps,
    )

    rng = np.random.default_rng(seed)
    q_values = np.zeros((env.n_states, env.n_actions), dtype=float)
    episode_returns = np.empty(episodes, dtype=float)

    for episode_index in range(episodes):
        eligibilities = np.zeros_like(q_values)
        state = env.start_state
        action = epsilon_greedy_action(q_values, state, epsilon, rng)
        episode_return = 0.0

        for _ in range(max_steps):
            next_state, reward, terminal = env.step(state, action)
            episode_return += reward

            if terminal:
                td_error = reward - q_values[state, action]
                next_action = None
            else:
                next_action = epsilon_greedy_action(
                    q_values,
                    next_state,
                    epsilon,
                    rng,
                )
                td_error = (
                    reward
                    + gamma * q_values[next_state, next_action]
                    - q_values[state, action]
                )

            eligibilities[state, action] += 1.0
            q_values += alpha * td_error * eligibilities
            eligibilities *= gamma * trace_decay

            if terminal:
                break

            state = next_state
            action = next_action
        else:
            raise RuntimeError(f"episode did not terminate after {max_steps} steps")

        episode_returns[episode_index] = episode_return

    return TraceControlResult(
        q_values=q_values,
        episode_returns=episode_returns,
    )


def _validate_parameters(
    episodes: int,
    alpha: float,
    epsilon: float,
    trace_decay: float,
    gamma: float,
    max_steps: int,
) -> None:
    """Validate common SARSA(lambda) parameters."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be in [0, 1]")
    if not 0.0 <= trace_decay <= 1.0:
        raise ValueError("trace_decay must be in [0, 1]")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
