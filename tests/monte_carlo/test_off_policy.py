"""Tests for off-policy Monte Carlo prediction."""

import numpy as np

from rl_foundations.mdp.dynamic_programming import policy_evaluation
from rl_foundations.mdp.gridworld import Action, Gridworld
from rl_foundations.monte_carlo.off_policy import (
    first_visit_off_policy_returns,
    off_policy_mc_prediction,
)
from rl_foundations.monte_carlo.prediction import EpisodeStep


def _target_policy(env: Gridworld) -> np.ndarray:
    """Build a deterministic policy that moves to the upper-left terminal."""
    policy = np.zeros((env.n_states, env.n_actions), dtype=float)

    for state in range(env.n_states):
        if state in env.terminal_states:
            policy[state] = 1.0 / env.n_actions
            continue

        row, _ = divmod(state, env.size)
        policy[state, Action.UP if row > 0 else Action.LEFT] = 1.0

    return policy


def test_first_visit_off_policy_returns_include_future_action_ratios() -> None:
    """A state's weight should include all target/behavior ratios after it."""
    episode = (
        EpisodeStep(state=0, action=0, reward=1.0),
        EpisodeStep(state=1, action=1, reward=2.0),
    )
    target = np.asarray([[0.5, 0.5], [0.0, 1.0]])
    behavior = np.asarray([[0.25, 0.75], [0.5, 0.5]])

    samples = first_visit_off_policy_returns(episode, target, behavior)

    assert samples == ((0, 3.0, 4.0), (1, 2.0, 2.0))


def test_behavior_policy_must_cover_target_actions() -> None:
    """Importance sampling is undefined without target-policy coverage."""
    env = Gridworld()
    target = _target_policy(env)
    behavior = target.copy()
    behavior[1] = 0.0
    behavior[1, Action.RIGHT] = 1.0

    try:
        off_policy_mc_prediction(env, target, behavior, episodes=1)
    except ValueError as exc:
        assert "cover" in str(exc)
    else:
        raise AssertionError("expected coverage validation to fail")


def test_weighted_importance_sampling_estimates_target_gridworld_values() -> None:
    """Weighted importance sampling should recover a simple target policy."""
    env = Gridworld()
    target = _target_policy(env)
    behavior = 0.8 * target + 0.2 / env.n_actions
    exact = policy_evaluation(env, target, theta=1e-12).values

    result = off_policy_mc_prediction(
        env,
        target,
        behavior,
        episodes=20_000,
        seed=3,
    )
    non_terminal = [state for state in range(env.n_states) if state not in env.terminal_states]
    rms_error = np.sqrt(
        np.mean((result.weighted_values[non_terminal] - exact[non_terminal]) ** 2)
    )

    assert rms_error < 0.15
