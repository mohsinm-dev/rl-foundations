"""Dyna-Q and Dyna-Q+ in a changing environment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_foundations.planning.changing_maze import ChangingMaze
from rl_foundations.planning.dyna import ModelTransition
from rl_foundations.temporal_difference.control import epsilon_greedy_action


@dataclass(frozen=True, slots=True)
class ChangingDynaResult:
    """Cumulative reward and action values from a fixed interaction budget."""

    q_values: np.ndarray
    cumulative_reward: np.ndarray


def dyna_q_changing(
    env: ChangingMaze,
    *,
    total_steps: int,
    planning_steps: int = 10,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    gamma: float = 0.95,
    seed: int = 0,
) -> ChangingDynaResult:
    """Run ordinary Dyna-Q while the environment changes once."""
    return _run_changing_dyna(
        env,
        total_steps=total_steps,
        planning_steps=planning_steps,
        kappa=0.0,
        alpha=alpha,
        epsilon=epsilon,
        gamma=gamma,
        seed=seed,
    )


def dyna_q_plus(
    env: ChangingMaze,
    *,
    total_steps: int,
    planning_steps: int = 10,
    kappa: float = 1e-3,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    gamma: float = 0.95,
    seed: int = 0,
) -> ChangingDynaResult:
    """Run Dyna-Q+ with a planning bonus for actions not tried recently."""
    if kappa <= 0.0:
        raise ValueError("kappa must be positive")

    return _run_changing_dyna(
        env,
        total_steps=total_steps,
        planning_steps=planning_steps,
        kappa=kappa,
        alpha=alpha,
        epsilon=epsilon,
        gamma=gamma,
        seed=seed,
    )


def _run_changing_dyna(
    env: ChangingMaze,
    *,
    total_steps: int,
    planning_steps: int,
    kappa: float,
    alpha: float,
    epsilon: float,
    gamma: float,
    seed: int,
) -> ChangingDynaResult:
    """Share real-interaction logic between Dyna-Q and Dyna-Q+."""
    _validate_parameters(total_steps, planning_steps, alpha, epsilon, gamma)
    rng = np.random.default_rng(seed)
    q_values = np.zeros((env.n_states, env.n_actions), dtype=float)
    cumulative_reward = np.zeros(total_steps, dtype=float)
    model: dict[tuple[int, int], ModelTransition] = {}
    last_tried: dict[tuple[int, int], int] = {}
    state = env.start_state
    reward_sum = 0.0

    for time_step in range(total_steps):
        action = epsilon_greedy_action(q_values, state, epsilon, rng)
        next_state, reward, terminal = env.step(state, action, time_step=time_step)
        _q_update(q_values, state, action, next_state, reward, terminal, alpha, gamma)

        if kappa > 0.0:
            _initialize_untried_actions(model, last_tried, state, env.n_actions)
        model[state, action] = ModelTransition(next_state, reward, terminal)
        last_tried[state, action] = time_step

        _planning_updates(
            q_values,
            model,
            last_tried,
            planning_steps,
            time_step,
            kappa,
            alpha,
            gamma,
            rng,
        )

        reward_sum += reward
        cumulative_reward[time_step] = reward_sum
        state = env.start_state if terminal else next_state

    return ChangingDynaResult(q_values=q_values, cumulative_reward=cumulative_reward)


def _initialize_untried_actions(
    model: dict[tuple[int, int], ModelTransition],
    last_tried: dict[tuple[int, int], int],
    state: int,
    n_actions: int,
) -> None:
    """Add self-loop model entries so Dyna-Q+ can plan about untried actions."""
    for action in range(n_actions):
        key = state, action
        if key in model:
            continue

        model[key] = ModelTransition(next_state=state, reward=0.0, terminal=False)
        last_tried[key] = 0


def _planning_updates(
    q_values: np.ndarray,
    model: dict[tuple[int, int], ModelTransition],
    last_tried: dict[tuple[int, int], int],
    planning_steps: int,
    time_step: int,
    kappa: float,
    alpha: float,
    gamma: float,
    rng: np.random.Generator,
) -> None:
    """Apply model backups, including the Dyna-Q+ exploration bonus."""
    if planning_steps == 0 or not model:
        return

    keys = tuple(model)
    for _ in range(planning_steps):
        state, action = keys[int(rng.integers(len(keys)))]
        transition = model[state, action]
        elapsed = max(time_step - last_tried[state, action], 0)
        bonus = kappa * np.sqrt(elapsed) if kappa > 0.0 else 0.0
        _q_update(
            q_values,
            state,
            action,
            transition.next_state,
            transition.reward + bonus,
            transition.terminal,
            alpha,
            gamma,
        )


def _q_update(
    q_values: np.ndarray,
    state: int,
    action: int,
    next_state: int,
    reward: float,
    terminal: bool,
    alpha: float,
    gamma: float,
) -> None:
    """Apply one Q-learning backup."""
    next_value = 0.0 if terminal else float(np.max(q_values[next_state]))
    target = reward + gamma * next_value
    q_values[state, action] += alpha * (target - q_values[state, action])


def _validate_parameters(
    total_steps: int,
    planning_steps: int,
    alpha: float,
    epsilon: float,
    gamma: float,
) -> None:
    """Validate common changing-Dyna parameters."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if planning_steps < 0:
        raise ValueError("planning_steps must be non-negative")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be in [0, 1]")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
