"""Compare SARSA(lambda) trace-decay settings on Cliff Walking."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rl_foundations.temporal_difference.cliff_walking import CliffWalking
from rl_foundations.temporal_difference.trace_control import sarsa_lambda


_TRACE_DECAYS = (0.0, 0.3, 0.7, 0.9)


def main() -> None:
    """Average episodic returns across independent SARSA(lambda) runs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.runs <= 0:
        raise ValueError("runs must be positive")

    env = CliffWalking()
    returns = {
        trace_decay: np.empty((args.runs, args.episodes), dtype=float)
        for trace_decay in _TRACE_DECAYS
    }

    for run in range(args.runs):
        run_seed = args.seed + run

        for trace_decay in _TRACE_DECAYS:
            result = sarsa_lambda(
                env,
                episodes=args.episodes,
                alpha=args.alpha,
                epsilon=args.epsilon,
                trace_decay=trace_decay,
                seed=run_seed,
            )
            returns[trace_decay][run] = result.episode_returns

    tail = min(50, args.episodes)

    for trace_decay in _TRACE_DECAYS:
        mean_returns = returns[trace_decay].mean(axis=0)
        print(
            f"lambda={trace_decay:.1f}: "
            f"mean return, last {tail}={mean_returns[-tail:].mean():.2f}"
        )

    if args.output is None:
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots()

    for trace_decay in _TRACE_DECAYS:
        axis.plot(
            returns[trace_decay].mean(axis=0),
            label=f"lambda={trace_decay:.1f}",
        )

    axis.set_xlabel("episode")
    axis.set_ylabel("return")
    axis.set_title("Cliff Walking: SARSA(lambda) with accumulating traces")
    axis.set_ylim(bottom=-150)
    axis.legend()
    figure.tight_layout()
    figure.savefig(args.output)
    plt.close(figure)


if __name__ == "__main__":
    main()
