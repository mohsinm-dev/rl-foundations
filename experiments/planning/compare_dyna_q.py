"""Compare different amounts of Dyna-Q planning in a deterministic maze."""

from __future__ import annotations

import argparse

import numpy as np

from rl_foundations.planning.dyna import dyna_q
from rl_foundations.planning.maze import Maze


def main() -> None:
    """Report learning speed as real environment steps per episode."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.runs <= 0:
        raise ValueError("runs must be positive")

    env = Maze()
    for planning_steps in (0, 5, 50):
        steps = np.empty((args.runs, args.episodes), dtype=float)
        for run in range(args.runs):
            result = dyna_q(
                env,
                episodes=args.episodes,
                planning_steps=planning_steps,
                seed=args.seed + run,
            )
            steps[run] = result.episode_steps

        tail = min(10, args.episodes)
        print(
            f"planning_steps={planning_steps}: "
            f"mean steps, last {tail}={steps[:, -tail:].mean():.2f}"
        )


if __name__ == "__main__":
    main()
