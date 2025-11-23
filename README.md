# Reinforcement Learning from First Principles

Small, explicit implementations of reinforcement-learning algorithms and experiments, based primarily on Sutton & Barto's *Reinforcement Learning: An Introduction*.

This repository is for understanding algorithms rather than providing a general-purpose RL library. The emphasis is on readable implementations, controlled experiments, and reproducing the qualitative behavior described in the literature.

## Current scope

The repository currently covers multi-armed bandits, finite-MDP planning, Monte Carlo prediction and control, one-step temporal-difference methods, n-step TD prediction and SARSA control, and TD(lambda) prediction and SARSA(lambda) control with eligibility traces.

The bandit module studies:

- sample-average and constant-step-size action-value estimates
- epsilon-greedy action selection
- optimistic initialization
- upper-confidence-bound (UCB) action selection
- gradient bandits
- stationary and drifting reward distributions

The bandit experiment compares methods on the 10-armed testbed and repeats the comparison under gradual nonstationarity.

The finite-MDP module adds a small 4x4 Gridworld together with:

- an explicit transition model `p(s', r | s, a)`
- iterative policy evaluation
- greedy policy improvement
- policy iteration
- value iteration

These implementations keep the Bellman expectation and optimality backups visible instead of hiding them behind an environment or planning framework.

The Monte Carlo module then removes access to the model, estimates values from complete sampled episodes, improves an epsilon-soft policy from learned action values, and evaluates target policies from off-policy experience with importance sampling. Later modules add model-based planning and linear value-function approximation. The temporal-difference module replaces complete returns with bootstrapped targets, first with TD(0), SARSA, and Q-learning, then with longer n-step targets for prediction and on-policy control. Eligibility traces add a backward-view mechanism that propagates each TD error through recently visited states and state-action pairs.

## Why bandits first?

Bandits isolate one of the core reinforcement-learning problems: learning from reward while deciding how much to explore. The nonstationary testbed also introduces a theme that matters throughout this repository: an agent may need to keep adapting because the world does not stay fixed.

## Setup

```bash
uv sync --dev
```

Run the tests:

```bash
uv run pytest
```

Run the bandit experiment:

```bash
uv run python experiments/bandits/compare_methods.py \
    --runs 500 \
    --steps 1000 \
    --seed 0 \
    --output figures/bandits.png
```

For a faster local check:

```bash
uv run python experiments/bandits/compare_methods.py --runs 50 --steps 200 --seed 0
```

Run the Gridworld planning comparison:

```bash
uv run python experiments/gridworld/compare_planning.py --output figures/value-iteration.png
```

Run first-visit Monte Carlo prediction against the exact Gridworld values:

```bash
uv run python experiments/monte_carlo/predict_gridworld.py --output figures/mc-prediction.png
```

Run first-visit Monte Carlo control:

```bash
uv run python experiments/monte_carlo/control_gridworld.py --episodes 30000 --epsilon 0.1
```

Compare ordinary and weighted importance sampling:

```bash
uv run python experiments/monte_carlo/compare_importance_sampling.py --episodes 20000
```

Run TD(0) prediction on the five-state random walk:

```bash
uv run python experiments/temporal_difference/predict_random_walk.py --episodes 100 --alpha 0.1
```

Compare SARSA and Q-learning on Cliff Walking:

```bash
uv run python experiments/temporal_difference/compare_control.py --runs 10 --episodes 500
```

Compare n-step TD prediction horizons:

```bash
uv run python experiments/temporal_difference/compare_n_step_prediction.py --runs 100 --episodes 10
```

Compare n-step SARSA horizons on Cliff Walking:

```bash
uv run python experiments/temporal_difference/compare_n_step_control.py --runs 20 --episodes 500
```

Compare TD(lambda) trace-decay settings on the 19-state random walk:

```bash
uv run python experiments/temporal_difference/compare_lambda_prediction.py --runs 100 --episodes 20
```

Compare SARSA(lambda) trace-decay settings on Cliff Walking:

```bash
uv run python experiments/temporal_difference/compare_lambda_control.py --runs 20 --episodes 500
```

## Structure

```text
rl-foundations/
├── src/rl_foundations/
│   ├── bandits/
│   ├── mdp/
│   │   ├── core.py
│   │   ├── gridworld.py
│   │   ├── policies.py
│   │   └── dynamic_programming.py
│   ├── monte_carlo/
│   │   ├── prediction.py
│   │   └── control.py
│   ├── temporal_difference/
│       ├── random_walk.py
│       ├── cliff_walking.py
│       ├── prediction.py
│       ├── control.py
│       ├── n_step_prediction.py
│       ├── n_step_control.py
│       ├── trace_prediction.py
│   │   └── trace_control.py
│   ├── planning/
│   │   ├── maze.py
│   │   ├── changing_maze.py
│   │   ├── dyna.py
│   │   └── dyna_plus.py
│   └── approximation/
│       ├── linear_prediction.py
│       ├── mountain_car.py
│       ├── tile_coding.py
│       └── semi_gradient_control.py
├── experiments/
│   ├── bandits/
│   ├── gridworld/
│   ├── monte_carlo/
│   ├── temporal_difference/
├── tests/
│   ├── mdp/
│   ├── monte_carlo/
│   ├── temporal_difference/
└── notes/
    ├── 02-bandits.md
    ├── 03-mdps.md
    ├── 04-dynamic-programming.md
    ├── 05-monte-carlo.md
    ├── 06-temporal-difference.md
    ├── 07-n-step.md
    └── 08-eligibility-traces.md
```

## Roadmap

- [x] Multi-armed bandits
- [x] Finite Markov decision processes
- [x] Dynamic programming
- [x] Monte Carlo prediction and on-policy control
- [x] Off-policy Monte Carlo methods
- [x] Temporal-difference learning: TD(0), SARSA, and Q-learning
- [x] n-step TD and SARSA
- [x] Eligibility traces: TD(lambda) and SARSA(lambda)
- [x] Planning and Dyna
- [x] Linear function approximation
- [ ] Policy-gradient methods

## References

- Richard S. Sutton and Andrew G. Barto. *Reinforcement Learning: An Introduction*, 2nd edition, Chapters 2-12.
- University of Alberta Reinforcement Learning specialization, multi-armed bandits material.
