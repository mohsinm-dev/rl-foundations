"""Compare REINFORCE with and without a learned baseline."""

from __future__ import annotations

import argparse

import numpy as np

from rl_foundations.policy_gradient.reinforce import reinforce, reinforce_with_baseline
from rl_foundations.policy_gradient.short_corridor import ShortCorridor


def main() -> None:
    """Average short-corridor returns across independent policy-gradient runs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1_500)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.runs <= 0:
        raise ValueError("runs must be positive")

    env = ShortCorridor()
    plain_returns = np.empty((args.runs, args.episodes), dtype=float)
    baseline_returns = np.empty((args.runs, args.episodes), dtype=float)
    plain_right = np.empty(args.runs, dtype=float)
    baseline_right = np.empty(args.runs, dtype=float)

    for run in range(args.runs):
        seed = args.seed + run
        plain = reinforce(env, episodes=args.episodes, seed=seed)
        baseline = reinforce_with_baseline(env, episodes=args.episodes, seed=seed)
        plain_returns[run] = plain.episode_returns
        baseline_returns[run] = baseline.episode_returns
        plain_right[run] = plain.right_action_probabilities[-1]
        baseline_right[run] = baseline.right_action_probabilities[-1]

    tail = min(50, args.episodes)
    print(f"REINFORCE mean return, last {tail}={plain_returns[:, -tail:].mean():.2f}")
    print(
        f"REINFORCE + baseline mean return, last {tail}="
        f"{baseline_returns[:, -tail:].mean():.2f}"
    )
    print(f"REINFORCE final P(right)={plain_right.mean():.3f}")
    print(f"baseline final P(right)={baseline_right.mean():.3f}")


if __name__ == "__main__":
    main()
