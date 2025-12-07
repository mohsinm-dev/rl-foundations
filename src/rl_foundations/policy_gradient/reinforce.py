"""REINFORCE with and without a learned state-value baseline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_foundations.policy_gradient.short_corridor import ShortCorridor


@dataclass(frozen=True, slots=True)
class ReinforceResult:
    """Final policy preferences and episodic learning history."""

    preferences: np.ndarray
    episode_returns: np.ndarray
    right_action_probabilities: np.ndarray


def softmax_policy(preferences: np.ndarray) -> np.ndarray:
    """Convert action preferences into a numerically stable softmax policy."""
    preferences = np.asarray(preferences, dtype=float)
    if preferences.ndim != 1 or preferences.size == 0:
        raise ValueError("preferences must be a non-empty one-dimensional array")

    shifted = preferences - np.max(preferences)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum()


def reinforce(
    env: ShortCorridor,
    *,
    episodes: int,
    alpha: float = 1e-4,
    gamma: float = 1.0,
    seed: int = 0,
    max_steps: int = 10_000,
) -> ReinforceResult:
    """Learn a state-independent stochastic policy with episodic REINFORCE."""
    _validate_parameters(episodes, alpha, gamma, max_steps)
    rng = np.random.default_rng(seed)
    preferences = np.zeros(env.n_actions, dtype=float)
    episode_returns = np.empty(episodes, dtype=float)
    probability_history = np.empty(episodes + 1, dtype=float)
    probability_history[0] = softmax_policy(preferences)[1]

    for episode_index in range(episodes):
        _, actions, rewards = _generate_episode(env, preferences, rng, max_steps)
        returns = _returns(rewards, gamma)

        for time_step, (action, state_return) in enumerate(zip(actions, returns, strict=True)):
            probabilities = softmax_policy(preferences)
            gradient = -probabilities
            gradient[action] += 1.0
            preferences += alpha * (gamma**time_step) * state_return * gradient

        episode_returns[episode_index] = float(rewards.sum())
        probability_history[episode_index + 1] = softmax_policy(preferences)[1]

    return ReinforceResult(
        preferences=preferences,
        episode_returns=episode_returns,
        right_action_probabilities=probability_history,
    )


def reinforce_with_baseline(
    env: ShortCorridor,
    *,
    episodes: int,
    policy_alpha: float = 2e-4,
    baseline_alpha: float = 0.1,
    gamma: float = 1.0,
    seed: int = 0,
    max_steps: int = 10_000,
) -> ReinforceResult:
    """Run REINFORCE with a learned state-value baseline."""
    _validate_parameters(episodes, policy_alpha, gamma, max_steps)
    if not 0.0 < baseline_alpha <= 1.0:
        raise ValueError("baseline_alpha must be in (0, 1]")

    rng = np.random.default_rng(seed)
    preferences = np.zeros(env.n_actions, dtype=float)
    baseline = np.zeros(env.terminal_state, dtype=float)
    episode_returns = np.empty(episodes, dtype=float)
    probability_history = np.empty(episodes + 1, dtype=float)
    probability_history[0] = softmax_policy(preferences)[1]

    for episode_index in range(episodes):
        states, actions, rewards = _generate_episode(env, preferences, rng, max_steps)
        returns = _returns(rewards, gamma)

        for time_step, (state, action, state_return) in enumerate(
            zip(states, actions, returns, strict=True)
        ):
            advantage = state_return - baseline[state]
            baseline[state] += baseline_alpha * advantage
            probabilities = softmax_policy(preferences)
            gradient = -probabilities
            gradient[action] += 1.0
            preferences += policy_alpha * (gamma**time_step) * advantage * gradient

        episode_returns[episode_index] = float(rewards.sum())
        probability_history[episode_index + 1] = softmax_policy(preferences)[1]

    return ReinforceResult(
        preferences=preferences,
        episode_returns=episode_returns,
        right_action_probabilities=probability_history,
    )


def expected_return(right_probability: float) -> float:
    """Return the exact undiscounted start-state return for a fixed policy."""
    if not 0.0 < right_probability < 1.0:
        raise ValueError("right_probability must be in (0, 1)")

    expected_steps = 2.0 * (right_probability - 2.0) / (
        right_probability * (right_probability - 1.0)
    )
    return -expected_steps


def _generate_episode(
    env: ShortCorridor,
    preferences: np.ndarray,
    rng: np.random.Generator,
    max_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample one episode under the current state-independent policy."""
    state = env.start_state
    states: list[int] = []
    actions: list[int] = []
    rewards: list[float] = []

    for _ in range(max_steps):
        probabilities = softmax_policy(preferences)
        action = int(rng.choice(env.n_actions, p=probabilities))
        next_state, reward, terminal = env.step(state, action)
        states.append(state)
        actions.append(action)
        rewards.append(reward)

        if terminal:
            return (
                np.asarray(states, dtype=np.int64),
                np.asarray(actions, dtype=np.int64),
                np.asarray(rewards, dtype=float),
            )

        state = next_state

    raise RuntimeError(f"episode did not terminate after {max_steps} steps")


def _returns(rewards: np.ndarray, gamma: float) -> np.ndarray:
    """Compute discounted returns from every time step in one episode."""
    returns = np.empty_like(rewards, dtype=float)
    future_return = 0.0

    for index in range(len(rewards) - 1, -1, -1):
        future_return = rewards[index] + gamma * future_return
        returns[index] = future_return

    return returns


def _validate_parameters(episodes: int, alpha: float, gamma: float, max_steps: int) -> None:
    """Validate shared REINFORCE hyperparameters."""
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if alpha <= 0.0:
        raise ValueError("alpha must be positive")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
