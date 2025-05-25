"""Dynamic-programming methods for small finite MDPs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_foundations.mdp.gridworld import Gridworld
from rl_foundations.mdp.policies import validate_policy


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Result of iterative policy evaluation."""

    values: np.ndarray
    sweeps: int
    residuals: np.ndarray


def action_value(
    env: Gridworld,
    values: np.ndarray,
    state: int,
    action: int,
    gamma: float,
) -> float:
    """Compute one Bellman backup for a state-action pair."""
    total = 0.0
    for transition in env.transitions(state, action):
        continuation = 0.0 if transition.terminal else gamma * values[transition.next_state]
        total += transition.probability * (transition.reward + continuation)
    return float(total)


def policy_evaluation(
    env: Gridworld,
    policy: np.ndarray,
    *,
    gamma: float = 1.0,
    theta: float = 1e-10,
    max_sweeps: int = 100_000,
) -> EvaluationResult:
    """Evaluate a fixed policy with synchronous Bellman expectation backups."""
    _validate_solver_inputs(gamma=gamma, theta=theta, max_sweeps=max_sweeps)
    validate_policy(policy, env.n_states, env.n_actions)

    values = np.zeros(env.n_states, dtype=float)
    residuals: list[float] = []

    for sweep in range(1, max_sweeps + 1):
        updated = values.copy()

        for state in range(env.n_states):
            if state in env.terminal_states:
                updated[state] = 0.0
                continue

            updated[state] = sum(
                policy[state, action]
                * action_value(env, values, state, action, gamma)
                for action in range(env.n_actions)
            )

        residual = float(np.max(np.abs(updated - values)))
        residuals.append(residual)
        values = updated

        if residual < theta:
            return EvaluationResult(values, sweep, np.asarray(residuals))

    raise RuntimeError(f"policy evaluation did not converge after {max_sweeps} sweeps")


def _validate_solver_inputs(*, gamma: float, theta: float, max_sweeps: int) -> None:
    """Validate common dynamic-programming parameters."""
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    if theta <= 0.0:
        raise ValueError("theta must be positive")
    if max_sweeps <= 0:
        raise ValueError("max_sweeps must be positive")


@dataclass(frozen=True, slots=True)
class PolicyIterationResult:
    """Result of policy iteration."""

    values: np.ndarray
    policy: np.ndarray
    iterations: int
    evaluation_sweeps: int


@dataclass(frozen=True, slots=True)
class ValueIterationResult:
    """Result of value iteration."""

    values: np.ndarray
    policy: np.ndarray
    sweeps: int
    residuals: np.ndarray


def greedy_policy(env: Gridworld, values: np.ndarray, *, gamma: float = 1.0) -> np.ndarray:
    """Return a policy greedy with respect to ``values``.

    Probability is split uniformly across tied maximizing actions. Terminal
    states keep a uniform policy because their action choice is irrelevant.
    """
    if values.shape != (env.n_states,):
        raise ValueError(f"values must have shape {(env.n_states,)}")
    _validate_solver_inputs(gamma=gamma, theta=1.0, max_sweeps=1)

    policy = np.full((env.n_states, env.n_actions), 1.0 / env.n_actions, dtype=float)

    for state in range(env.n_states):
        if state in env.terminal_states:
            continue

        action_values = np.asarray(
            [action_value(env, values, state, action, gamma) for action in range(env.n_actions)]
        )
        best_actions = np.flatnonzero(np.isclose(action_values, np.max(action_values)))
        policy[state] = 0.0
        policy[state, best_actions] = 1.0 / len(best_actions)

    return policy


def policy_iteration(
    env: Gridworld,
    *,
    gamma: float = 1.0,
    theta: float = 1e-10,
    max_iterations: int = 1_000,
) -> PolicyIterationResult:
    """Find an optimal policy by alternating evaluation and greedy improvement."""
    _validate_solver_inputs(gamma=gamma, theta=theta, max_sweeps=max_iterations)

    from rl_foundations.mdp.policies import uniform_random_policy  # pylint: disable=import-outside-toplevel

    policy = uniform_random_policy(env.n_states, env.n_actions)
    evaluation_sweeps = 0

    for iteration in range(1, max_iterations + 1):
        evaluation = policy_evaluation(env, policy, gamma=gamma, theta=theta)
        evaluation_sweeps += evaluation.sweeps
        improved_policy = greedy_policy(env, evaluation.values, gamma=gamma)

        if np.allclose(improved_policy, policy):
            return PolicyIterationResult(
                values=evaluation.values,
                policy=policy,
                iterations=iteration,
                evaluation_sweeps=evaluation_sweeps,
            )

        policy = improved_policy

    raise RuntimeError(f"policy iteration did not converge after {max_iterations} iterations")


def value_iteration(
    env: Gridworld,
    *,
    gamma: float = 1.0,
    theta: float = 1e-10,
    max_sweeps: int = 100_000,
) -> ValueIterationResult:
    """Find the optimal value function with Bellman optimality backups."""
    _validate_solver_inputs(gamma=gamma, theta=theta, max_sweeps=max_sweeps)

    values = np.zeros(env.n_states, dtype=float)
    residuals: list[float] = []

    for sweep in range(1, max_sweeps + 1):
        updated = values.copy()

        for state in range(env.n_states):
            if state in env.terminal_states:
                updated[state] = 0.0
                continue

            updated[state] = max(
                action_value(env, values, state, action, gamma)
                for action in range(env.n_actions)
            )

        residual = float(np.max(np.abs(updated - values)))
        residuals.append(residual)
        values = updated

        if residual < theta:
            return ValueIterationResult(
                values=values,
                policy=greedy_policy(env, values, gamma=gamma),
                sweeps=sweep,
                residuals=np.asarray(residuals),
            )

    raise RuntimeError(f"value iteration did not converge after {max_sweeps} sweeps")
