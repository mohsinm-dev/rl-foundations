"""On-policy Monte Carlo control with epsilon-soft policies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_foundations.mdp.gridworld import Gridworld
from rl_foundations.monte_carlo.prediction import EpisodeStep, generate_episode


@dataclass(frozen=True, slots=True)
class ControlResult:
    """Action-value estimates, sample counts, and the final behavior policy."""

    q_values: np.ndarray
    counts: np.ndarray
    policy: np.ndarray


def first_visit_action_returns(
    episode: tuple[EpisodeStep, ...],
    *,
    gamma: float = 1.0,
) -> tuple[tuple[int, int, float], ...]:
    """Return first-visit ``(state, action, return)`` tuples from an episode."""
    _validate_gamma(gamma)
    if not episode:
        return ()

    returns = np.empty(len(episode), dtype=float)
    future_return = 0.0

    for index in range(len(episode) - 1, -1, -1):
        future_return = episode[index].reward + gamma * future_return
        returns[index] = future_return

    first_visits: list[tuple[int, int, float]] = []
    visited: set[tuple[int, int]] = set()

    for index, step in enumerate(episode):
        key = (step.state, step.action)
        if key in visited:
            continue

        visited.add(key)
        first_visits.append((step.state, step.action, float(returns[index])))

    return tuple(first_visits)


def epsilon_greedy_policy(
    q_values: np.ndarray,
    *,
    epsilon: float,
    terminal_states: frozenset[int] = frozenset(),
) -> np.ndarray:
    """Construct an epsilon-greedy policy, splitting exploitation across ties."""
    if q_values.ndim != 2:
        raise ValueError("q_values must be a two-dimensional array")
    if q_values.shape[1] == 0:
        raise ValueError("q_values must contain at least one action")
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be in [0, 1]")

    n_states, n_actions = q_values.shape
    policy = np.full((n_states, n_actions), epsilon / n_actions, dtype=float)

    for state in range(n_states):
        if state in terminal_states:
            policy[state] = 1.0 / n_actions
            continue

        best_actions = np.flatnonzero(np.isclose(q_values[state], np.max(q_values[state])))
        policy[state, best_actions] += (1.0 - epsilon) / len(best_actions)

    return policy


def first_visit_mc_control(
    env: Gridworld,
    *,
    episodes: int,
    epsilon: float = 0.1,
    gamma: float = 1.0,
    seed: int = 0,
    max_steps: int = 10_000,
) -> ControlResult:
    """Learn an epsilon-soft policy with first-visit Monte Carlo control."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if not 0.0 < epsilon <= 1.0:
        raise ValueError("epsilon must be in (0, 1]")
    _validate_gamma(gamma)

    rng = np.random.default_rng(seed)
    q_values = np.zeros((env.n_states, env.n_actions), dtype=float)
    counts = np.zeros((env.n_states, env.n_actions), dtype=np.int64)
    policy = epsilon_greedy_policy(
        q_values,
        epsilon=epsilon,
        terminal_states=env.terminal_states,
    )

    for _ in range(episodes):
        episode = generate_episode(env, policy, rng, max_steps=max_steps)
        visited_states: set[int] = set()

        for state, action, action_return in first_visit_action_returns(episode, gamma=gamma):
            counts[state, action] += 1
            q_values[state, action] += (
                action_return - q_values[state, action]
            ) / counts[state, action]
            visited_states.add(state)

        for state in visited_states:
            policy[state] = _epsilon_greedy_row(q_values[state], epsilon)

    return ControlResult(q_values=q_values, counts=counts, policy=policy)


def greedy_policy_from_q(
    q_values: np.ndarray,
    *,
    terminal_states: frozenset[int] = frozenset(),
) -> np.ndarray:
    """Return the greedy policy induced by a table of action values."""
    return epsilon_greedy_policy(
        q_values,
        epsilon=0.0,
        terminal_states=terminal_states,
    )


def _epsilon_greedy_row(action_values: np.ndarray, epsilon: float) -> np.ndarray:
    """Return one epsilon-greedy action-probability row."""
    n_actions = len(action_values)
    probabilities = np.full(n_actions, epsilon / n_actions, dtype=float)
    best_actions = np.flatnonzero(np.isclose(action_values, np.max(action_values)))
    probabilities[best_actions] += (1.0 - epsilon) / len(best_actions)
    return probabilities


def _validate_gamma(gamma: float) -> None:
    """Validate a discount factor."""
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
