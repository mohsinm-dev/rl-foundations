"""Dyna-Q for learning from real and simulated experience."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_foundations.planning.maze import Maze
from rl_foundations.temporal_difference.control import epsilon_greedy_action


@dataclass(frozen=True, slots=True)
class ModelTransition:
    """A deterministic transition stored by the learned tabular model."""

    next_state: int
    reward: float
    terminal: bool


@dataclass(frozen=True, slots=True)
class DynaQResult:
    """Learned action values and real environment steps per episode."""

    q_values: np.ndarray
    episode_steps: np.ndarray


def dyna_q(
    env: Maze,
    *,
    episodes: int,
    planning_steps: int,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    gamma: float = 0.95,
    seed: int = 0,
    max_steps: int = 100_000,
) -> DynaQResult:
    """Learn with Q-learning plus random replay from a learned one-step model."""
    _validate_parameters(episodes, planning_steps, alpha, epsilon, gamma, max_steps)
    rng = np.random.default_rng(seed)
    q_values = np.zeros((env.n_states, env.n_actions), dtype=float)
    episode_steps = np.empty(episodes, dtype=np.int64)
    model: dict[tuple[int, int], ModelTransition] = {}

    for episode_index in range(episodes):
        state = env.start_state

        for step_index in range(1, max_steps + 1):
            action = epsilon_greedy_action(q_values, state, epsilon, rng)
            next_state, reward, terminal = env.step(state, action)
            _q_learning_update(q_values, state, action, next_state, reward, terminal, alpha, gamma)
            model[state, action] = ModelTransition(next_state, reward, terminal)
            _planning_updates(q_values, model, planning_steps, alpha, gamma, rng)

            if terminal:
                episode_steps[episode_index] = step_index
                break

            state = next_state
        else:
            raise RuntimeError(f"episode did not terminate after {max_steps} steps")

    return DynaQResult(q_values=q_values, episode_steps=episode_steps)


def greedy_episode(
    env: Maze,
    q_values: np.ndarray,
    *,
    max_steps: int = 1_000,
) -> tuple[int, ...]:
    """Return the states in one deterministic greedy rollout."""
    if q_values.shape != (env.n_states, env.n_actions):
        raise ValueError(f"q_values must have shape {(env.n_states, env.n_actions)}")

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


def _planning_updates(
    q_values: np.ndarray,
    model: dict[tuple[int, int], ModelTransition],
    planning_steps: int,
    alpha: float,
    gamma: float,
    rng: np.random.Generator,
) -> None:
    """Apply Q-learning backups to transitions sampled from the model."""
    if planning_steps == 0 or not model:
        return

    keys = tuple(model)
    for _ in range(planning_steps):
        state, action = keys[int(rng.integers(len(keys)))]
        transition = model[state, action]
        _q_learning_update(
            q_values,
            state,
            action,
            transition.next_state,
            transition.reward,
            transition.terminal,
            alpha,
            gamma,
        )


def _q_learning_update(
    q_values: np.ndarray,
    state: int,
    action: int,
    next_state: int,
    reward: float,
    terminal: bool,
    alpha: float,
    gamma: float,
) -> None:
    """Apply one tabular Q-learning update."""
    next_value = 0.0 if terminal else float(np.max(q_values[next_state]))
    target = reward + gamma * next_value
    q_values[state, action] += alpha * (target - q_values[state, action])


def _validate_parameters(
    episodes: int,
    planning_steps: int,
    alpha: float,
    epsilon: float,
    gamma: float,
    max_steps: int,
) -> None:
    """Validate common Dyna-Q hyperparameters."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if planning_steps < 0:
        raise ValueError("planning_steps must be non-negative")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be in [0, 1]")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
