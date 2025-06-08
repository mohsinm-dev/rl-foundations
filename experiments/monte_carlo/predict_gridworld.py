"""Compare first-visit Monte Carlo prediction with exact policy evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rl_foundations.mdp.dynamic_programming import policy_evaluation
from rl_foundations.mdp.gridworld import Gridworld
from rl_foundations.mdp.policies import uniform_random_policy
from rl_foundations.monte_carlo.prediction import first_visit_mc_prediction


def main() -> None:
    """Run the Gridworld Monte Carlo prediction comparison."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-episodes", type=int, default=20_000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.max_episodes < 10:
        raise ValueError("max-episodes must be at least 10")

    env = Gridworld()
    policy = uniform_random_policy(env.n_states, env.n_actions)
    exact = policy_evaluation(env, policy, gamma=1.0, theta=1e-12).values
    non_terminal = np.asarray(
        [state for state in range(env.n_states) if state not in env.terminal_states]
    )
    checkpoints = _checkpoints(args.max_episodes)
    errors = []

    for episodes in checkpoints:
        estimate = first_visit_mc_prediction(env, policy, episodes=episodes, seed=args.seed)
        rmse = float(np.sqrt(np.mean((estimate.values[non_terminal] - exact[non_terminal]) ** 2)))
        errors.append(rmse)
        print(f"episodes={episodes:>6}  rmse={rmse:.4f}")

    if args.output is None:
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4))
    plt.plot(checkpoints, errors, marker="o")
    plt.xscale("log")
    plt.xlabel("episodes")
    plt.ylabel("RMSE against exact value")
    plt.title("First-visit Monte Carlo prediction")
    plt.tight_layout()
    plt.savefig(args.output, dpi=160)


def _checkpoints(max_episodes: int) -> list[int]:
    """Return logarithmically spaced episode counts including the maximum."""
    raw = np.geomspace(10, max_episodes, num=6).astype(int)
    return sorted(set(int(value) for value in raw))


if __name__ == "__main__":
    main()
