"""Small deterministic Gridworld from Sutton & Barto Chapter 3."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

from rl_foundations.mdp.core import Transition


class Action(IntEnum):
    """Cardinal Gridworld actions."""

    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


_ACTION_DELTAS = {
    Action.UP: (-1, 0),
    Action.RIGHT: (0, 1),
    Action.DOWN: (1, 0),
    Action.LEFT: (0, -1),
}


@dataclass(frozen=True, slots=True)
class Gridworld:
    """A square deterministic Gridworld with absorbing terminal states.

    States are row-major integer indices. Every non-terminal transition receives
    ``step_reward``. Actions that would leave the grid keep the agent in place.
    """

    size: int = 4
    step_reward: float = -1.0
    terminal_states: frozenset[int] = field(default_factory=lambda: frozenset({0, 15}))

    def __post_init__(self) -> None:
        """Validate dimensions and terminal-state indices."""
        if self.size <= 1:
            raise ValueError("size must be greater than one")

        n_states = self.size * self.size
        if not self.terminal_states:
            raise ValueError("at least one terminal state is required")
        if any(state < 0 or state >= n_states for state in self.terminal_states):
            raise ValueError("terminal state is outside the grid")

    @property
    def n_states(self) -> int:
        """Return the number of states."""
        return self.size * self.size

    @property
    def n_actions(self) -> int:
        """Return the number of available actions."""
        return len(Action)

    def transitions(self, state: int, action: int) -> tuple[Transition, ...]:
        """Return the transition distribution for ``state`` and ``action``."""
        self._validate_state(state)
        try:
            action_enum = Action(action)
        except ValueError as exc:
            raise ValueError(f"action must be in [0, {self.n_actions})") from exc

        if state in self.terminal_states:
            return (Transition(1.0, state, 0.0, True),)

        row, column = divmod(state, self.size)
        row_delta, column_delta = _ACTION_DELTAS[action_enum]
        next_row = min(max(row + row_delta, 0), self.size - 1)
        next_column = min(max(column + column_delta, 0), self.size - 1)
        next_state = next_row * self.size + next_column

        return (
            Transition(
                probability=1.0,
                next_state=next_state,
                reward=self.step_reward,
                terminal=next_state in self.terminal_states,
            ),
        )

    def _validate_state(self, state: int) -> None:
        """Validate a state index."""
        if state < 0 or state >= self.n_states:
            raise ValueError(f"state must be in [0, {self.n_states})")
