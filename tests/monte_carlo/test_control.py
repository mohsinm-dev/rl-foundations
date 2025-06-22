"""Tests for on-policy Monte Carlo control."""

import numpy as np

from rl_foundations.mdp.dynamic_programming import policy_evaluation, value_iteration
from rl_foundations.mdp.gridworld import Gridworld
from rl_foundations.monte_carlo.control import (
    epsilon_greedy_policy,
    first_visit_action_returns,
    first_visit_mc_control,
    greedy_policy_from_q,
)
from rl_foundations.monte_carlo.prediction import EpisodeStep


def test_first_visit_action_returns_use_state_action_pairs() -> None:
    """Repeating a state with another action should count as a new first visit."""
    episode = (
        EpisodeStep(state=1, action=0, reward=1.0),
        EpisodeStep(state=1, action=1, reward=2.0),
        EpisodeStep(state=1, action=0, reward=3.0),
    )

    returns = first_visit_action_returns(episode)

    assert returns == ((1, 0, 6.0), (1, 1, 5.0))


def test_epsilon_greedy_policy_splits_mass_across_tied_actions() -> None:
    """Tied greedy actions should share exploitation probability."""
    q_values = np.asarray([[2.0, 2.0, 0.0, -1.0]])

    policy = epsilon_greedy_policy(q_values, epsilon=0.2)

    assert np.allclose(policy, [[0.45, 0.45, 0.05, 0.05]])


def test_mc_control_learns_near_optimal_gridworld_policy() -> None:
    """A learned greedy policy should approach the exact optimal Gridworld value."""
    env = Gridworld()
    result = first_visit_mc_control(env, episodes=10_000, epsilon=0.2, seed=4)
    learned_policy = greedy_policy_from_q(
        result.q_values,
        terminal_states=env.terminal_states,
    )

    learned_values = policy_evaluation(env, learned_policy, gamma=1.0, theta=1e-12).values
    optimal_values = value_iteration(env, gamma=1.0, theta=1e-12).values
    non_terminal = [state for state in range(env.n_states) if state not in env.terminal_states]

    assert np.max(optimal_values[non_terminal] - learned_values[non_terminal]) == 0.0
    assert np.all(result.counts[non_terminal].sum(axis=1) > 0)
