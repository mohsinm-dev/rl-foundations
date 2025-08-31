"""Compare TD(lambda) trace-decay settings on the random-walk task."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rl_foundations.temporal_difference.prediction import root_mean_square_error
from rl_foundations.temporal_difference.random_walk import RandomWalk
from rl_foundations.temporal_difference.trace_prediction import td_lambda_prediction


_TRACE_DECAYS = (0.0, 0.3, 0.7, 0.9)


def main() -> None:
    """Average RMS value error across independent TD(lambda) runs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.runs <= 0:
        raise ValueError("runs must be positive")

    env = RandomWalk(n_states=19)
    errors = {
        trace_decay: np.empty((args.runs, args.episodes + 1), dtype=float)
        for trace_decay in _TRACE_DECAYS
    }

    for run in range(args.runs):
        run_seed = args.seed + run

        for trace_decay in _TRACE_DECAYS:
            result = td_lambda_prediction(
                env,
                episodes=args.episodes,
                alpha=args.alpha,
                trace_decay=trace_decay,
                seed=run_seed,
            )
            errors[trace_decay][run] = [
                root_mean_square_error(values, env.true_values)
                for values in result.history
            ]

    for trace_decay in _TRACE_DECAYS:
        final_error = errors[trace_decay].mean(axis=0)[-1]
        print(f"lambda={trace_decay:.1f}: final RMS error={final_error:.4f}")

    if args.output is None:
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots()

    for trace_decay in _TRACE_DECAYS:
        axis.plot(
            errors[trace_decay].mean(axis=0),
            label=f"lambda={trace_decay:.1f}",
        )

    axis.set_xlabel("episode")
    axis.set_ylabel("RMS value error")
    axis.set_title("Random walk: TD(lambda) with accumulating traces")
    axis.legend()
    figure.tight_layout()
    figure.savefig(args.output)
    plt.close(figure)


if __name__ == "__main__":
    main()
