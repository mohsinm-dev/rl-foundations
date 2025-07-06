# Temporal-difference learning

Temporal-difference methods learn from experience without waiting for a complete return. They update an estimate using another estimate, so they combine Monte Carlo sampling with dynamic-programming-style bootstrapping.

For state-value prediction, the one-step TD error is

```text
δ_t = R_{t+1} + γ V(S_{t+1}) - V(S_t)
```

and the update is

```text
V(S_t) <- V(S_t) + α δ_t
```

The important difference from Monte Carlo prediction is timing. Monte Carlo waits until the episode ends and then uses the observed return. TD(0) updates immediately after each transition.

## Random walk

The first experiment uses the five-state random walk from Sutton & Barto. Under an equiprobable left/right policy, the exact non-terminal values are

```text
1/6, 2/6, 3/6, 4/6, 5/6
```

A transition into the right terminal gives reward 1; all other rewards are 0. This makes it easy to compare learned TD estimates with known values.

## Bootstrapping

The target

```text
R_{t+1} + γ V(S_{t+1})
```

contains the learner's own current estimate. That is bootstrapping. It allows online updates but also means the target changes as learning proceeds.

Questions to keep in mind:

- How does the step size affect bias, variance, and adaptation speed?
- Why can TD learn before the final outcome of an episode is known?
- What changes when value estimates are used to choose actions as well as predict returns?
