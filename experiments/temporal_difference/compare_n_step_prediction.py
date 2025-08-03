"""Compare n-step TD horizons on the 19-state random walk."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rl_foundations.temporal_difference.n_step_prediction import n_step_td_prediction
from rl_foundations.temporal_difference.random_walk import RandomWalk


_DEFAULT_HORIZONS = (1, 2, 4, 8)


def main() -> None:
    """Average RMS value error across independent n-step TD runs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.episodes <= 0:
        raise ValueError("episodes must be positive")
    if args.runs <= 0:
        raise ValueError("runs must be positive")

    env = RandomWalk(n_states=19)
    errors: dict[int, np.ndarray] = {}

    for n in _DEFAULT_HORIZONS:
        run_errors = np.empty((args.runs, args.episodes + 1), dtype=float)

        for run in range(args.runs):
            result = n_step_td_prediction(
                env,
                episodes=args.episodes,
                n=n,
                alpha=args.alpha,
                seed=args.seed + run,
            )
            run_errors[run] = np.sqrt(
                np.mean(np.square(result.history - env.true_values), axis=1)
            )

        errors[n] = run_errors.mean(axis=0)
        print(f"n={n}: final RMS error={errors[n][-1]:.4f}")

    if args.output is None:
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots()

    for n, mean_error in errors.items():
        axis.plot(mean_error, label=f"n={n}")

    axis.set_xlabel("episode")
    axis.set_ylabel("RMS value error")
    axis.set_title("n-step TD on the 19-state random walk")
    axis.legend()
    figure.tight_layout()
    figure.savefig(args.output)
    plt.close(figure)


if __name__ == "__main__":
    main()
