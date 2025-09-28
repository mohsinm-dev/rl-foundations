"""Compare ordinary and weighted importance sampling on Gridworld."""

from __future__ import annotations

import argparse

import numpy as np

from rl_foundations.mdp.dynamic_programming import policy_evaluation
from rl_foundations.mdp.gridworld import Action, Gridworld
from rl_foundations.monte_carlo.off_policy import off_policy_mc_prediction


def top_left_policy(env: Gridworld) -> np.ndarray:
    """Return a deterministic policy that reaches the upper-left terminal."""
    policy = np.zeros((env.n_states, env.n_actions), dtype=float)

    for state in range(env.n_states):
        if state in env.terminal_states:
            policy[state] = 1.0 / env.n_actions
            continue

        row, column = divmod(state, env.size)
        action = Action.UP if row > 0 else Action.LEFT
        policy[state, action] = 1.0

    return policy


def epsilon_soft_behavior(target_policy: np.ndarray, epsilon: float) -> np.ndarray:
    """Mix a target policy with uniform exploration."""
    if not 0.0 < epsilon <= 1.0:
        raise ValueError("epsilon must be in (0, 1]")

    n_actions = target_policy.shape[1]
    return (1.0 - epsilon) * target_policy + epsilon / n_actions


def main() -> None:
    """Estimate one deterministic target policy from epsilon-soft behavior."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20_000)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env = Gridworld()
    target_policy = top_left_policy(env)
    behavior_policy = epsilon_soft_behavior(target_policy, args.epsilon)
    exact_values = policy_evaluation(env, target_policy, theta=1e-12).values
    result = off_policy_mc_prediction(
        env,
        target_policy,
        behavior_policy,
        episodes=args.episodes,
        seed=args.seed,
    )
    non_terminal = np.asarray(
        [state for state in range(env.n_states) if state not in env.terminal_states],
        dtype=int,
    )

    ordinary_error = float(
        np.sqrt(np.mean((result.ordinary_values[non_terminal] - exact_values[non_terminal]) ** 2))
    )
    weighted_error = float(
        np.sqrt(np.mean((result.weighted_values[non_terminal] - exact_values[non_terminal]) ** 2))
    )

    print(f"episodes={args.episodes}")
    print(f"ordinary importance sampling RMS error={ordinary_error:.4f}")
    print(f"weighted importance sampling RMS error={weighted_error:.4f}")


if __name__ == "__main__":
    main()
