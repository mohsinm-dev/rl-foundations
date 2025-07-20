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

## Control: SARSA and Q-learning

TD control learns action values while behavior changes. The two one-step methods here differ only in the value used for the next state.

SARSA uses the action actually selected by the behavior policy:

```text
Q(S_t, A_t) <- Q(S_t, A_t)
                 + α [R_{t+1} + γ Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)]
```

Q-learning instead uses the greedy next-action value:

```text
Q(S_t, A_t) <- Q(S_t, A_t)
                 + α [R_{t+1} + γ max_a Q(S_{t+1}, a) - Q(S_t, A_t)]
```

This makes SARSA on-policy and Q-learning off-policy. SARSA's target reflects the exploratory policy it is following. Q-learning learns toward a greedy target while behavior can remain epsilon-greedy.

## Cliff Walking

The 4x12 cliff task makes that distinction visible. The shortest route runs directly beside the cliff. Q-learning can learn that greedy route even while exploratory behavior occasionally falls off it. SARSA accounts for those exploratory actions in its updates and tends to learn a safer route during training.

The point of the experiment is not that one algorithm is universally better. It is that the target policy changes what is being learned.

Questions to keep in mind:

- What exactly makes SARSA on-policy?
- Why can Q-learning learn a policy different from the behavior producing its data?
- How does epsilon change the route preferred by SARSA?
- Why does the difference matter more when exploratory mistakes are costly?
