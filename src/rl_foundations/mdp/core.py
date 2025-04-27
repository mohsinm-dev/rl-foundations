"""Core data structures for small finite Markov decision processes."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Transition:
    """One possible outcome of taking an action in a state."""

    probability: float
    next_state: int
    reward: float
    terminal: bool

    def __post_init__(self) -> None:
        """Validate a transition probability."""
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("probability must be in [0, 1]")
