"""Track TD(0) value estimates on the five-state random walk."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rl_foundations.temporal_difference.prediction import root_mean_square_error, td0_prediction
from rl_foundations.temporal_difference.random_walk import RandomWalk


def main() -> None:
    """Run TD(0) prediction and optionally save value-estimate snapshots."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    env = RandomWalk()
    result = td0_prediction(
        env,
        episodes=args.episodes,
        alpha=args.alpha,
        seed=args.seed,
    )
    error = root_mean_square_error(result.values, env.true_values)

    print(f"episodes={args.episodes}")
    print(f"alpha={args.alpha:.3f}")
    print(f"rms error={error:.4f}")
    print("estimated values:", np.round(result.values, 3))
    print("true values:     ", np.round(env.true_values, 3))

    if args.output is None:
        return

    _plot_snapshots(result.history, env.true_values, args.output)


def _plot_snapshots(history: np.ndarray, true_values: np.ndarray, output: Path) -> None:
    """Plot selected TD value estimates against the analytical values."""
    output.parent.mkdir(parents=True, exist_ok=True)
    state_indices = np.arange(1, len(true_values) + 1)
    snapshot_indices = sorted({0, 1, 10, min(100, len(history) - 1), len(history) - 1})

    figure, axis = plt.subplots()
    axis.plot(state_indices, true_values, marker="o", label="true values")

    for episode_index in snapshot_indices:
        axis.plot(
            state_indices,
            history[episode_index],
            marker="o",
            label=f"episode {episode_index}",
        )

    axis.set_xlabel("state")
    axis.set_ylabel("value")
    axis.set_title("TD(0) prediction on the random walk")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output)
    plt.close(figure)


if __name__ == "__main__":
    main()
