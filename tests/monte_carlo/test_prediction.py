"""Tests for first-visit Monte Carlo prediction."""

import numpy as np

from rl_foundations.mdp.gridworld import Action, Gridworld
from rl_foundations.mdp.policies import uniform_random_policy
from rl_foundations.monte_carlo.prediction import (
    EpisodeStep,
    first_visit_mc_prediction,
    first_visit_state_returns,
    generate_episode,
)


def test_first_visit_returns_ignore_later_repeated_states() -> None:
    """Only the earliest occurrence of a repeated state should be updated."""
    episode = (
        EpisodeStep(state=1, action=0, reward=1.0),
        EpisodeStep(state=2, action=0, reward=2.0),
        EpisodeStep(state=1, action=0, reward=3.0),
    )

    returns = first_visit_state_returns(episode, gamma=1.0)

    assert returns == ((1, 6.0), (2, 5.0))


def test_discounted_first_visit_return() -> None:
    """Returns should discount rewards that arrive later in an episode."""
    episode = (
        EpisodeStep(state=1, action=0, reward=1.0),
        EpisodeStep(state=2, action=0, reward=2.0),
    )

    returns = first_visit_state_returns(episode, gamma=0.5)

    assert returns == ((1, 2.0), (2, 2.0))


def test_episode_generation_reaches_terminal_under_direct_policy() -> None:
    """A policy that moves toward the top-left terminal should terminate."""
    env = Gridworld()
    policy = _toward_top_left_policy(env)
    rng = np.random.default_rng(7)

    episode = generate_episode(env, policy, rng, start_state=10)

    assert episode
    assert len(episode) == 4


def test_mc_prediction_recovers_deterministic_policy_values() -> None:
    """MC should recover exact returns when the policy and dynamics are deterministic."""
    env = Gridworld()
    policy = _toward_top_left_policy(env)

    result = first_visit_mc_prediction(env, policy, episodes=5_000, seed=11)

    expected = np.asarray(
        [
            0.0, -1.0, -2.0, -3.0,
            -1.0, -2.0, -3.0, -4.0,
            -2.0, -3.0, -4.0, -5.0,
            -3.0, -4.0, -5.0, 0.0,
        ]
    )
    visited = result.counts > 0

    assert np.all(visited[[state for state in range(env.n_states) if state not in env.terminal_states]])
    assert np.allclose(result.values, expected)


def _toward_top_left_policy(env: Gridworld) -> np.ndarray:
    """Return a deterministic policy that moves left, then up, to state zero."""
    policy = np.zeros((env.n_states, env.n_actions), dtype=float)

    for state in range(env.n_states):
        if state in env.terminal_states:
            policy[state] = 1.0 / env.n_actions
            continue

        _, column = divmod(state, env.size)
        action = Action.LEFT if column > 0 else Action.UP
        policy[state, action] = 1.0

    return policy
