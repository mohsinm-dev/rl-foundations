"""Tests for Dyna-Q+ in a changing maze."""

import numpy as np

from rl_foundations.mdp.gridworld import Action
from rl_foundations.planning.changing_maze import ChangingMaze
from rl_foundations.planning.dyna_plus import dyna_q_changing, dyna_q_plus


def test_maze_change_opens_the_old_blocked_shortcut() -> None:
    """The cell directly above the lower-left corridor should open after change."""
    env = ChangingMaze(change_step=10)
    state = (env.rows // 2 + 1) * env.columns

    before, _, _ = env.step(state, Action.UP, time_step=9)
    after, _, _ = env.step(state, Action.UP, time_step=10)

    assert before == state
    assert after != state


def test_dyna_q_plus_collects_more_reward_after_shortcut_appears() -> None:
    """The exploration bonus should help discover the newly opened route."""
    env = ChangingMaze(change_step=1_500)
    ordinary_scores = []
    plus_scores = []

    for seed in range(6):
        ordinary = dyna_q_changing(env, total_steps=4_500, planning_steps=10, seed=seed)
        plus = dyna_q_plus(env, total_steps=4_500, planning_steps=10, seed=seed)
        ordinary_scores.append(ordinary.cumulative_reward[-1] - ordinary.cumulative_reward[1_499])
        plus_scores.append(plus.cumulative_reward[-1] - plus.cumulative_reward[1_499])

    assert np.mean(plus_scores) > np.mean(ordinary_scores)


def test_dyna_q_plus_produces_finite_action_values() -> None:
    """Planning bonuses should not destabilize the tabular value estimates."""
    env = ChangingMaze(change_step=500)
    result = dyna_q_plus(env, total_steps=1_500, planning_steps=10, seed=1)

    assert np.all(np.isfinite(result.q_values))
    assert result.cumulative_reward[-1] > 0.0
