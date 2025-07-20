"""Tests for one-step temporal-difference control."""

import numpy as np

from rl_foundations.mdp.gridworld import Action
from rl_foundations.temporal_difference.cliff_walking import CliffWalking
from rl_foundations.temporal_difference.control import (
    epsilon_greedy_action,
    greedy_episode,
    q_learning,
    sarsa,
)


def test_entering_cliff_returns_to_start_with_large_penalty() -> None:
    """A right step from the start should fall into the cliff and reset."""
    env = CliffWalking()

    next_state, reward, terminal = env.step(env.start_state, Action.RIGHT)

    assert next_state == env.start_state
    assert reward == -100.0
    assert terminal is False


def test_epsilon_greedy_breaks_greedy_ties_across_actions() -> None:
    """Zero epsilon should still randomize among equal maximum values."""
    rng = np.random.default_rng(5)
    q_values = np.zeros((1, 4), dtype=float)

    actions = {epsilon_greedy_action(q_values, 0, 0.0, rng) for _ in range(50)}

    assert len(actions) > 1


def test_sarsa_and_q_learning_improve_cliff_walking_returns() -> None:
    """Both one-step control methods should improve with repeated episodes."""
    env = CliffWalking()

    sarsa_result = sarsa(env, episodes=500, alpha=0.5, epsilon=0.1, seed=2)
    q_result = q_learning(env, episodes=500, alpha=0.5, epsilon=0.1, seed=2)

    for result in (sarsa_result, q_result):
        assert result.episode_returns[-50:].mean() > result.episode_returns[:50].mean()
        path = greedy_episode(env, result.q_values)
        assert path[0] == env.start_state
        assert path[-1] == env.goal_state
