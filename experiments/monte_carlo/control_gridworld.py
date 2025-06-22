"""Learn Gridworld control with first-visit Monte Carlo updates."""

from __future__ import annotations

import argparse

import numpy as np

from rl_foundations.mdp.dynamic_programming import policy_evaluation, value_iteration
from rl_foundations.mdp.gridworld import Gridworld
from rl_foundations.monte_carlo.control import first_visit_mc_control, greedy_policy_from_q


def main() -> None:
    """Compare learned Monte Carlo control with exact optimal values."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=30_000)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env = Gridworld()
    result = first_visit_mc_control(
        env,
        episodes=args.episodes,
        epsilon=args.epsilon,
        seed=args.seed,
    )
    learned_policy = greedy_policy_from_q(
        result.q_values,
        terminal_states=env.terminal_states,
    )
    learned_values = policy_evaluation(env, learned_policy, theta=1e-12).values
    optimal_values = value_iteration(env, theta=1e-12).values
    non_terminal = np.asarray(
        [state for state in range(env.n_states) if state not in env.terminal_states]
    )
    value_gap = float(np.mean(optimal_values[non_terminal] - learned_values[non_terminal]))

    print(f"episodes={args.episodes}")
    print(f"epsilon={args.epsilon:.3f}")
    print(f"mean value gap={value_gap:.4f}")
    print("learned greedy values:")
    print(learned_values.reshape(env.size, env.size))


if __name__ == "__main__":
    main()
