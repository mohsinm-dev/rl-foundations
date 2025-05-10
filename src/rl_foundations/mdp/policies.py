"""Policy helpers for finite tabular MDPs."""

from __future__ import annotations

import numpy as np


def uniform_random_policy(n_states: int, n_actions: int) -> np.ndarray:
    """Return a policy that selects every action with equal probability."""
    if n_states <= 0:
        raise ValueError("n_states must be positive")
    if n_actions <= 0:
        raise ValueError("n_actions must be positive")

    return np.full((n_states, n_actions), 1.0 / n_actions, dtype=float)


def validate_policy(policy: np.ndarray, n_states: int, n_actions: int) -> None:
    """Validate shape and per-state probability mass for a tabular policy."""
    if policy.shape != (n_states, n_actions):
        raise ValueError(f"policy must have shape {(n_states, n_actions)}")
    if np.any(policy < 0.0):
        raise ValueError("policy probabilities must be non-negative")
    if not np.allclose(policy.sum(axis=1), 1.0):
        raise ValueError("policy probabilities must sum to one in every state")
