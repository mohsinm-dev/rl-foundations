"""Tests for the finite Gridworld environment."""

import pytest

from rl_foundations.mdp.gridworld import Action, Gridworld


def test_gridworld_moves_between_adjacent_states() -> None:
    """An in-bounds action should move to the adjacent cell."""
    env = Gridworld()

    transition = env.transitions(state=5, action=Action.RIGHT)[0]

    assert transition.probability == 1.0
    assert transition.next_state == 6
    assert transition.reward == -1.0
    assert not transition.terminal


def test_gridworld_boundary_action_leaves_state_unchanged() -> None:
    """An action against an outer wall should leave the agent in place."""
    env = Gridworld()

    transition = env.transitions(state=1, action=Action.UP)[0]

    assert transition.next_state == 1
    assert transition.reward == -1.0


def test_gridworld_terminal_state_is_absorbing() -> None:
    """Terminal states should self-loop without another step penalty."""
    env = Gridworld()

    transition = env.transitions(state=0, action=Action.RIGHT)[0]

    assert transition.next_state == 0
    assert transition.reward == 0.0
    assert transition.terminal


def test_gridworld_rejects_invalid_state() -> None:
    """State indices outside the grid should fail explicitly."""
    env = Gridworld()

    with pytest.raises(ValueError, match="state must be"):
        env.transitions(state=env.n_states, action=Action.UP)
