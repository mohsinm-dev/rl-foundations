"""First-visit Monte Carlo prediction for finite episodic MDPs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rl_foundations.mdp.gridworld import Gridworld
from rl_foundations.mdp.policies import validate_policy


@dataclass(frozen=True, slots=True)
class EpisodeStep:
    """One state, action, and subsequent reward from an episode."""

    state: int
    action: int
    reward: float


@dataclass(frozen=True, slots=True)
class PredictionResult:
    """Value estimates and first-visit sample counts."""

    values: np.ndarray
    counts: np.ndarray


def generate_episode(
    env: Gridworld,
    policy: np.ndarray,
    rng: np.random.Generator,
    *,
    start_state: int | None = None,
    max_steps: int = 10_000,
) -> tuple[EpisodeStep, ...]:
    """Sample one episode by following ``policy`` until a terminal state."""
    validate_policy(policy, env.n_states, env.n_actions)
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")

    state = _initial_state(env, rng, start_state)
    steps: list[EpisodeStep] = []

    for _ in range(max_steps):
        action = int(rng.choice(env.n_actions, p=policy[state]))
        transitions = env.transitions(state, action)
        probabilities = np.asarray([transition.probability for transition in transitions])
        transition_index = int(rng.choice(len(transitions), p=probabilities))
        transition = transitions[transition_index]

        steps.append(EpisodeStep(state=state, action=action, reward=transition.reward))
        if transition.terminal:
            return tuple(steps)

        state = transition.next_state

    raise RuntimeError(f"episode did not terminate after {max_steps} steps")


def first_visit_state_returns(
    episode: tuple[EpisodeStep, ...],
    *,
    gamma: float = 1.0,
) -> tuple[tuple[int, float], ...]:
    """Return ``(state, return)`` pairs for each state's first visit."""
    _validate_gamma(gamma)
    if not episode:
        return ()

    returns = np.empty(len(episode), dtype=float)
    future_return = 0.0

    for index in range(len(episode) - 1, -1, -1):
        future_return = episode[index].reward + gamma * future_return
        returns[index] = future_return

    first_visits: list[tuple[int, float]] = []
    visited: set[int] = set()

    for index, step in enumerate(episode):
        if step.state in visited:
            continue

        visited.add(step.state)
        first_visits.append((step.state, float(returns[index])))

    return tuple(first_visits)


def first_visit_mc_prediction(
    env: Gridworld,
    policy: np.ndarray,
    *,
    episodes: int,
    gamma: float = 1.0,
    seed: int = 0,
    max_steps: int = 10_000,
) -> PredictionResult:
    """Estimate state values from complete episodes using first-visit MC."""
    validate_policy(policy, env.n_states, env.n_actions)
    _validate_gamma(gamma)
    if episodes <= 0:
        raise ValueError("episodes must be positive")

    rng = np.random.default_rng(seed)
    values = np.zeros(env.n_states, dtype=float)
    counts = np.zeros(env.n_states, dtype=np.int64)

    for _ in range(episodes):
        episode = generate_episode(env, policy, rng, max_steps=max_steps)
        for state, state_return in first_visit_state_returns(episode, gamma=gamma):
            counts[state] += 1
            values[state] += (state_return - values[state]) / counts[state]

    return PredictionResult(values=values, counts=counts)


def _initial_state(
    env: Gridworld,
    rng: np.random.Generator,
    start_state: int | None,
) -> int:
    """Resolve an explicit start state or sample a non-terminal state."""
    if start_state is not None:
        if start_state < 0 or start_state >= env.n_states:
            raise ValueError(f"start_state must be in [0, {env.n_states})")
        if start_state in env.terminal_states:
            raise ValueError("start_state must be non-terminal")
        return start_state

    candidates = np.asarray(
        [state for state in range(env.n_states) if state not in env.terminal_states],
        dtype=int,
    )
    return int(rng.choice(candidates))


def _validate_gamma(gamma: float) -> None:
    """Validate a discount factor."""
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
