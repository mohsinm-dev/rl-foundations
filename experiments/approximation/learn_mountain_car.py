"""Learn Mountain Car with tile-coded semi-gradient SARSA."""

from __future__ import annotations

import argparse

from rl_foundations.approximation.mountain_car import MountainCar
from rl_foundations.approximation.semi_gradient_control import semi_gradient_sarsa
from rl_foundations.approximation.tile_coding import TileCoder


def main() -> None:
    """Report how episode length changes during training."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--epsilon", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env = MountainCar()
    tile_coder = TileCoder(
        position_range=(env.min_position, env.max_position),
        velocity_range=(-env.max_speed, env.max_speed),
        n_actions=env.n_actions,
    )
    result = semi_gradient_sarsa(
        env,
        tile_coder,
        episodes=args.episodes,
        alpha=args.alpha,
        epsilon=args.epsilon,
        seed=args.seed,
    )
    window = min(20, args.episodes)

    print(f"mean steps, first {window}={result.episode_steps[:window].mean():.2f}")
    print(f"mean steps, last {window}={result.episode_steps[-window:].mean():.2f}")


if __name__ == "__main__":
    main()
