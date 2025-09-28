"""Off-policy Monte Carlo prediction with importance sampling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_foundations.mdp.gridworld import Gridworld
from rl_foundations.mdp.policies import validate_policy
from rl_foundations.monte_carlo.prediction import EpisodeStep, generate_episode


@dataclass(frozen=True, slots=True)
class OffPolicyPredictionResult:
    """Ordinary and weighted importance-sampling value estimates."""

    ordinary_values: np.ndarray
    weighted_values: np.ndarray
    counts: np.ndarray
    cumulative_weights: np.ndarray


def first_visit_off_policy_returns(
    episode: tuple[EpisodeStep, ...],
    target_policy: np.ndarray,
    behavior_policy: np.ndarray,
    *,
    gamma: float = 1.0,
) -> tuple[tuple[int, float, float], ...]:
    """Return first-visit ``(state, return, importance weight)`` tuples."""
    if target_policy.shape != behavior_policy.shape:
        raise ValueError("target_policy and behavior_policy must have the same shape")
    _validate_gamma(gamma)
    _validate_coverage(target_policy, behavior_policy)
    if not episode:
        return ()

    returns = np.empty(len(episode), dtype=float)
    weights = np.empty(len(episode), dtype=float)
    future_return = 0.0
    importance_weight = 1.0

    for index in range(len(episode) - 1, -1, -1):
        step = episode[index]
        future_return = step.reward + gamma * future_return
        ratio = target_policy[step.state, step.action] / behavior_policy[step.state, step.action]
        importance_weight *= ratio
        returns[index] = future_return
        weights[index] = importance_weight

    first_visits: list[tuple[int, float, float]] = []
    visited: set[int] = set()

    for index, step in enumerate(episode):
        if step.state in visited:
            continue

        visited.add(step.state)
        first_visits.append((step.state, float(returns[index]), float(weights[index])))

    return tuple(first_visits)


def off_policy_mc_prediction(
    env: Gridworld,
    target_policy: np.ndarray,
    behavior_policy: np.ndarray,
    *,
    episodes: int,
    gamma: float = 1.0,
    seed: int = 0,
    max_steps: int = 10_000,
) -> OffPolicyPredictionResult:
    """Estimate a target policy while sampling episodes from another policy."""
    validate_policy(target_policy, env.n_states, env.n_actions)
    validate_policy(behavior_policy, env.n_states, env.n_actions)
    _validate_gamma(gamma)
    _validate_coverage(target_policy, behavior_policy)
    if episodes <= 0:
        raise ValueError("episodes must be positive")

    rng = np.random.default_rng(seed)
    ordinary_sums = np.zeros(env.n_states, dtype=float)
    weighted_sums = np.zeros(env.n_states, dtype=float)
    counts = np.zeros(env.n_states, dtype=np.int64)
    cumulative_weights = np.zeros(env.n_states, dtype=float)

    for _ in range(episodes):
        episode = generate_episode(env, behavior_policy, rng, max_steps=max_steps)
        samples = first_visit_off_policy_returns(
            episode,
            target_policy,
            behavior_policy,
            gamma=gamma,
        )

        for state, state_return, weight in samples:
            counts[state] += 1
            ordinary_sums[state] += weight * state_return
            cumulative_weights[state] += weight
            weighted_sums[state] += weight * state_return

    ordinary_values = np.divide(
        ordinary_sums,
        counts,
        out=np.zeros_like(ordinary_sums),
        where=counts > 0,
    )
    weighted_values = np.divide(
        weighted_sums,
        cumulative_weights,
        out=np.zeros_like(weighted_sums),
        where=cumulative_weights > 0.0,
    )

    return OffPolicyPredictionResult(
        ordinary_values=ordinary_values,
        weighted_values=weighted_values,
        counts=counts,
        cumulative_weights=cumulative_weights,
    )


def _validate_coverage(target_policy: np.ndarray, behavior_policy: np.ndarray) -> None:
    """Require behavior support wherever the target can select an action."""
    if np.any((target_policy > 0.0) & (behavior_policy <= 0.0)):
        raise ValueError("behavior_policy must cover every target-policy action")


def _validate_gamma(gamma: float) -> None:
    """Validate a discount factor."""
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
