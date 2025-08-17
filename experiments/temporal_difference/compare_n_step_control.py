"""Compare n-step SARSA backup horizons on Cliff Walking."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rl_foundations.temporal_difference.cliff_walking import CliffWalking
from rl_foundations.temporal_difference.n_step_control import n_step_sarsa


_DEFAULT_HORIZONS = (1, 2, 4, 8)


def main() -> None:
    """Average episodic returns across independent n-step SARSA runs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.episodes <= 0:
        raise ValueError("episodes must be positive")
    if args.runs <= 0:
        raise ValueError("runs must be positive")

    env = CliffWalking()
    mean_returns: dict[int, np.ndarray] = {}

    for n in _DEFAULT_HORIZONS:
        returns = np.empty((args.runs, args.episodes), dtype=float)

        for run in range(args.runs):
            result = n_step_sarsa(
                env,
                episodes=args.episodes,
                n=n,
                alpha=args.alpha,
                epsilon=args.epsilon,
                seed=args.seed + run,
            )
            returns[run] = result.episode_returns

        mean_returns[n] = returns.mean(axis=0)
        tail = min(50, args.episodes)
        print(
            f"n={n}: mean return over final {tail} episodes="
            f"{mean_returns[n][-tail:].mean():.2f}"
        )

    if args.output is None:
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots()

    for n, values in mean_returns.items():
        axis.plot(values, label=f"n={n}")

    axis.set_xlabel("episode")
    axis.set_ylabel("return")
    axis.set_title("n-step SARSA on Cliff Walking")
    axis.set_ylim(bottom=-150)
    axis.legend()
    figure.tight_layout()
    figure.savefig(args.output)
    plt.close(figure)


if __name__ == "__main__":
    main()
