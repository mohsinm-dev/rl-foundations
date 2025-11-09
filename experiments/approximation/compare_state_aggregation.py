"""Compare state-aggregation resolutions on random-walk prediction."""

from __future__ import annotations

import argparse

from rl_foundations.approximation.linear_prediction import (
    semi_gradient_td_prediction,
    state_aggregation_features,
)
from rl_foundations.temporal_difference.prediction import root_mean_square_error
from rl_foundations.temporal_difference.random_walk import RandomWalk


def main() -> None:
    """Report approximation error for different numbers of feature groups."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", type=int, default=19)
    parser.add_argument("--episodes", type=int, default=2_000)
    parser.add_argument("--alpha", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env = RandomWalk(n_states=args.states)
    group_counts = tuple(count for count in (3, 5, 10, args.states) if count <= args.states)

    for n_groups in dict.fromkeys(group_counts):
        features = state_aggregation_features(env.n_states, n_groups)
        result = semi_gradient_td_prediction(
            env,
            features,
            episodes=args.episodes,
            alpha=args.alpha,
            seed=args.seed,
        )
        error = root_mean_square_error(result.values, env.true_values)
        print(f"groups={n_groups}: RMS error={error:.4f}")


if __name__ == "__main__":
    main()
