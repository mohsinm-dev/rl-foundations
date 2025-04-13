"""Compare standard bandit methods on stationary and drifting testbeds."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import typing
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rl_foundations.bandits.agents import EpsilonGreedyAgent, GradientBanditAgent, UCBAgent
from rl_foundations.bandits.experiment import ExperimentResult, run_bandit_experiment


class BanditAgent(typing.Protocol):
    """Interface shared by bandit agents used in this experiment."""

    def select_action(self) -> int:
        """Choose the next action."""
        ...

    def update(self, action: int, reward: float) -> None:
        """Update from one observed reward."""
        ...


AgentFactory = Callable[[np.random.Generator], BanditAgent]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=500)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def build_agents(n_actions: int) -> dict[str, AgentFactory]:
    """Return the methods compared in the Chapter 2 experiment."""
    return {
        "epsilon-greedy, sample average": lambda rng: EpsilonGreedyAgent(
            n_actions=n_actions,
            rng=rng,
            epsilon=0.1,
        ),
        "epsilon-greedy, alpha=0.1": lambda rng: EpsilonGreedyAgent(
            n_actions=n_actions,
            rng=rng,
            epsilon=0.1,
            step_size=0.1,
        ),
        "optimistic greedy": lambda rng: EpsilonGreedyAgent(
            n_actions=n_actions,
            rng=rng,
            epsilon=0.0,
            step_size=0.1,
            initial_value=5.0,
        ),
        "UCB": lambda rng: UCBAgent(
            n_actions=n_actions,
            rng=rng,
            c=2.0,
        ),
        "gradient bandit": lambda rng: GradientBanditAgent(
            n_actions=n_actions,
            rng=rng,
            step_size=0.1,
        ),
    }


def evaluate(
    agents: dict[str, AgentFactory],
    *,
    runs: int,
    steps: int,
    seed: int,
    drift_std: float,
    initial_std: float,
) -> dict[str, ExperimentResult]:
    """Evaluate each agent under the same experiment configuration."""
    results: dict[str, ExperimentResult] = {}
    for name, factory in agents.items():
        results[name] = run_bandit_experiment(
            factory,
            runs=runs,
            steps=steps,
            seed=seed,
            n_actions=10,
            drift_std=drift_std,
            initial_std=initial_std,
        )
    return results


def plot_results(
    stationary: dict[str, ExperimentResult],
    drifting: dict[str, ExperimentResult],
    *,
    output: Path | None,
) -> None:
    """Plot reward curves for stationary and drifting environments."""
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)

    for name, result in stationary.items():
        axes[0, 0].plot(result.mean_reward, label=name)
        axes[0, 1].plot(result.optimal_action_rate, label=name)
    axes[0, 0].set_title("Stationary: average reward")
    axes[0, 0].set_ylabel("Reward")
    axes[0, 1].set_title("Stationary: optimal action")
    axes[0, 1].set_ylabel("Fraction optimal")
    axes[0, 0].legend(fontsize=8)

    for name, result in drifting.items():
        axes[1, 0].plot(result.mean_reward, label=name)
        axes[1, 1].plot(result.optimal_action_rate, label=name)
    axes[1, 0].set_title("Drifting: average reward")
    axes[1, 0].set_xlabel("Step")
    axes[1, 0].set_ylabel("Reward")
    axes[1, 1].set_title("Drifting: optimal action")
    axes[1, 1].set_xlabel("Step")
    axes[1, 1].set_ylabel("Fraction optimal")

    figure.tight_layout()
    if output is None:
        plt.show()
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)


def main() -> None:
    """Run the stationary and nonstationary comparisons."""
    args = parse_args()
    agents = build_agents(n_actions=10)

    stationary = evaluate(
        agents,
        runs=args.runs,
        steps=args.steps,
        seed=args.seed,
        drift_std=0.0,
        initial_std=1.0,
    )
    drifting = evaluate(
        agents,
        runs=args.runs,
        steps=args.steps,
        seed=args.seed + 10_000,
        drift_std=0.01,
        initial_std=0.0,
    )
    plot_results(stationary, drifting, output=args.output)


if __name__ == "__main__":
    main()
