"""Compare Dyna-Q and Dyna-Q+ after a maze shortcut appears."""

from __future__ import annotations

import argparse

import numpy as np

from rl_foundations.planning.changing_maze import ChangingMaze
from rl_foundations.planning.dyna_plus import dyna_q_changing, dyna_q_plus


def main() -> None:
    """Report reward collected before and after the environment changes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=6_000)
    parser.add_argument("--change-step", type=int, default=2_000)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--planning-steps", type=int, default=10)
    parser.add_argument("--kappa", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.runs <= 0:
        raise ValueError("runs must be positive")

    env = ChangingMaze(change_step=args.change_step)
    ordinary = np.empty((args.runs, args.steps), dtype=float)
    plus = np.empty((args.runs, args.steps), dtype=float)

    for run in range(args.runs):
        seed = args.seed + run
        ordinary[run] = dyna_q_changing(
            env,
            total_steps=args.steps,
            planning_steps=args.planning_steps,
            seed=seed,
        ).cumulative_reward
        plus[run] = dyna_q_plus(
            env,
            total_steps=args.steps,
            planning_steps=args.planning_steps,
            kappa=args.kappa,
            seed=seed,
        ).cumulative_reward

    ordinary_after = ordinary[:, -1] - ordinary[:, args.change_step - 1]
    plus_after = plus[:, -1] - plus[:, args.change_step - 1]
    print(f"Dyna-Q reward after change={ordinary_after.mean():.2f}")
    print(f"Dyna-Q+ reward after change={plus_after.mean():.2f}")


if __name__ == "__main__":
    main()
