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

