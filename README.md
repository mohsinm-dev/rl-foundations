# Reinforcement Learning from First Principles

Small, explicit implementations of reinforcement-learning algorithms and experiments, based primarily on Sutton & Barto's *Reinforcement Learning: An Introduction*.

This repository is for understanding algorithms rather than providing a general-purpose RL library. The emphasis is on readable implementations, controlled experiments, and reproducing the qualitative behavior described in the literature.

## Current scope

The first module studies multi-armed bandits:

- sample-average and constant-step-size action-value estimates
- epsilon-greedy action selection
- optimistic initialization
- upper-confidence-bound (UCB) action selection
- gradient bandits
- stationary and drifting reward distributions

The main experiment compares methods on the 10-armed testbed and then repeats the comparison under gradual nonstationarity.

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

## Structure

```text
rl-foundations/
├── src/rl_foundations/bandits/
│   ├── agents.py
│   ├── environment.py
│   └── experiment.py
├── experiments/bandits/
│   └── compare_methods.py
├── tests/
│   ├── test_agents.py
│   ├── test_environment.py
│   └── test_experiment.py
└── notes/
    └── 02-bandits.md
```

## Roadmap

- [x] Multi-armed bandits
- [ ] Finite Markov decision processes
- [ ] Dynamic programming
- [ ] Monte Carlo methods
- [ ] Temporal-difference learning
- [ ] n-step methods and eligibility traces
- [ ] Planning and Dyna
- [ ] Linear function approximation
- [ ] Policy-gradient methods

## References

- Richard S. Sutton and Andrew G. Barto. *Reinforcement Learning: An Introduction*, 2nd edition, Chapter 2.
- University of Alberta Reinforcement Learning specialization, multi-armed bandits material.
