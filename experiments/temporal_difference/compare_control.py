"""Compare SARSA and Q-learning on the cliff-walking task."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rl_foundations.temporal_difference.cliff_walking import CliffWalking
from rl_foundations.temporal_difference.control import q_learning, sarsa


def main() -> None:
    """Average episodic returns across independent Cliff Walking runs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.runs <= 0:
        raise ValueError("runs must be positive")

    env = CliffWalking()
    sarsa_returns = np.empty((args.runs, args.episodes), dtype=float)
    q_learning_returns = np.empty((args.runs, args.episodes), dtype=float)

    for run in range(args.runs):
        run_seed = args.seed + run
        sarsa_returns[run] = sarsa(
            env,
            episodes=args.episodes,
            alpha=args.alpha,
            epsilon=args.epsilon,
            seed=run_seed,
        ).episode_returns
        q_learning_returns[run] = q_learning(
            env,
            episodes=args.episodes,
            alpha=args.alpha,
            epsilon=args.epsilon,
            seed=run_seed,
        ).episode_returns

    mean_sarsa = sarsa_returns.mean(axis=0)
    mean_q_learning = q_learning_returns.mean(axis=0)
    tail = min(50, args.episodes)

    print(f"runs={args.runs}")
    print(f"episodes={args.episodes}")
    print(f"SARSA mean return, last {tail}: {mean_sarsa[-tail:].mean():.2f}")
    print(f"Q-learning mean return, last {tail}: {mean_q_learning[-tail:].mean():.2f}")

    if args.output is None:
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots()
    axis.plot(mean_sarsa, label="SARSA")
    axis.plot(mean_q_learning, label="Q-learning")
    axis.set_xlabel("episode")
    axis.set_ylabel("return")
    axis.set_title("Cliff Walking: on-policy vs off-policy TD control")
    axis.set_ylim(bottom=-150)
    axis.legend()
    figure.tight_layout()
    figure.savefig(args.output)
    plt.close(figure)


if __name__ == "__main__":
    main()
