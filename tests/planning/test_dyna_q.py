"""Tests for tabular Dyna-Q planning."""

import numpy as np

from rl_foundations.mdp.gridworld import Action
from rl_foundations.planning.dyna import dyna_q, greedy_episode
from rl_foundations.planning.maze import Maze


def test_maze_blocks_obstacle_cells() -> None:
    """Moving into an obstacle should leave the agent in the same state."""
    env = Maze()
    state = 3 * env.columns + 1

    next_state, reward, terminal = env.step(state, Action.RIGHT)

    assert next_state == state
    assert reward == 0.0
    assert terminal is False


def test_planning_reduces_real_experience_needed() -> None:
    """Dyna planning should improve late-episode path length on the maze."""
    env = Maze()
    no_planning = dyna_q(env, episodes=40, planning_steps=0, seed=4)
    planning = dyna_q(env, episodes=40, planning_steps=20, seed=4)

    assert planning.episode_steps[-10:].mean() < no_planning.episode_steps[-10:].mean()


def test_dyna_q_learns_a_greedy_path_to_goal() -> None:
    """A trained Dyna-Q agent should greedily reach the maze goal."""
    env = Maze()
    result = dyna_q(env, episodes=50, planning_steps=20, seed=2)
    path = greedy_episode(env, result.q_values)

    assert path[0] == env.start_state
    assert path[-1] == env.goal_state
    assert len(path) < 30
    assert np.all(np.isfinite(result.q_values))
