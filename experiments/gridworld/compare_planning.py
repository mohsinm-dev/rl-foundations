"""Compare policy iteration and value iteration on the 4x4 Gridworld."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rl_foundations.mdp.dynamic_programming import policy_iteration, value_iteration
from rl_foundations.mdp.gridworld import Action, Gridworld


_ACTION_SYMBOLS = {
    Action.UP: "^",
    Action.RIGHT: ">",
    Action.DOWN: "v",
    Action.LEFT: "<",
}


def format_policy(env: Gridworld, policy: np.ndarray) -> str:
    """Render a tabular policy as compact action symbols."""
    rows: list[str] = []

    for row in range(env.size):
        cells: list[str] = []
        for column in range(env.size):
            state = row * env.size + column
            if state in env.terminal_states:
                cells.append("T")
                continue

            actions = np.flatnonzero(policy[state] > 0.0)
            symbols = "".join(_ACTION_SYMBOLS[Action(int(action))] for action in actions)
            cells.append(symbols)
        rows.append("\t".join(cells))

    return "\n".join(rows)


def plot_residuals(residuals: np.ndarray, output: Path) -> None:
    """Save the value-iteration Bellman residual by sweep."""
    output.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(np.arange(1, len(residuals) + 1), residuals)
    axis.set_xlabel("Sweep")
    axis.set_ylabel("Max value change")
    axis.set_title("Value iteration convergence")
    axis.set_yscale("symlog", linthresh=1e-12)
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main() -> None:
    """Run the planning comparison."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--theta", type=float, default=1e-10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    env = Gridworld()
    policy_result = policy_iteration(env, gamma=args.gamma, theta=args.theta)
    value_result = value_iteration(env, gamma=args.gamma, theta=args.theta)

    if not np.allclose(policy_result.values, value_result.values, atol=max(args.theta, 1e-8)):
        raise RuntimeError("planning methods converged to different value functions")

    print(f"policy iteration: {policy_result.iterations} improvement rounds, "
          f"{policy_result.evaluation_sweeps} evaluation sweeps")
    print(f"value iteration:  {value_result.sweeps} sweeps")
    print("\noptimal values:")
    print(value_result.values.reshape(env.size, env.size))
    print("\none optimal policy (ties retained):")
    print(format_policy(env, value_result.policy))

    if args.output is not None:
        plot_residuals(value_result.residuals, args.output)
        print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
