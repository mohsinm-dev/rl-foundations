"""Semi-gradient TD prediction with linear state features."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_foundations.temporal_difference.random_walk import RandomWalk


@dataclass(frozen=True, slots=True)
class LinearPredictionResult:
    """Learned weights and the implied non-terminal state values."""

    weights: np.ndarray
    values: np.ndarray


def state_aggregation_features(n_states: int, n_groups: int) -> np.ndarray:
    """Return one-hot state-aggregation features including zero terminal rows."""
    if n_states <= 0:
        raise ValueError("n_states must be positive")
    if n_groups <= 0 or n_groups > n_states:
        raise ValueError("n_groups must be in [1, n_states]")

    features = np.zeros((n_states + 2, n_groups), dtype=float)
    group_indices = np.minimum(
        np.arange(n_states, dtype=int) * n_groups // n_states,
        n_groups - 1,
    )
    features[np.arange(1, n_states + 1), group_indices] = 1.0
    return features


def one_hot_features(n_states: int) -> np.ndarray:
    """Return one independent feature for every non-terminal state."""
    return state_aggregation_features(n_states, n_states)


def semi_gradient_td_prediction(
    env: RandomWalk,
    features: np.ndarray,
    *,
    episodes: int,
    alpha: float = 0.1,
    gamma: float = 1.0,
    initial_weights: np.ndarray | None = None,
    seed: int = 0,
) -> LinearPredictionResult:
    """Estimate values with one-step semi-gradient TD and linear features."""
    _validate_features(env, features)
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")

    n_features = features.shape[1]
    weights = (
        np.zeros(n_features, dtype=float)
        if initial_weights is None
        else np.asarray(initial_weights, dtype=float).copy()
    )
    if weights.shape != (n_features,):
        raise ValueError(f"initial_weights must have shape {(n_features,)}")

    rng = np.random.default_rng(seed)

    for _ in range(episodes):
        state = env.start_state

        while True:
            next_state, reward, terminal = env.step(state, rng)
            value = float(features[state] @ weights)
            next_value = 0.0 if terminal else float(features[next_state] @ weights)
            td_error = reward + gamma * next_value - value
            weights += alpha * td_error * features[state]

            if terminal:
                break

            state = next_state

    values = features[1 : env.n_states + 1] @ weights
    return LinearPredictionResult(weights=weights, values=values)


def _validate_features(env: RandomWalk, features: np.ndarray) -> None:
    """Validate a feature matrix for the random-walk state numbering."""
    if features.ndim != 2:
        raise ValueError("features must be a two-dimensional array")
    if features.shape[0] != env.n_states + 2:
        raise ValueError(f"features must have {env.n_states + 2} rows")
    if features.shape[1] == 0:
        raise ValueError("features must contain at least one feature")
    if not np.allclose(features[[0, env.right_terminal]], 0.0):
        raise ValueError("terminal-state feature rows must be zero")
