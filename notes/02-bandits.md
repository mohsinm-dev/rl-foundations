# Multi-armed bandits

## Question

How should an agent choose actions when it has to learn which actions are good while simultaneously collecting reward?

The bandit setting removes state transitions and delayed credit assignment, leaving the exploration/exploitation problem in a clean form.

## Incremental action-value estimation

For an action selected at time `t`, the sample-average estimate can be written incrementally as

```text
Q <- Q + alpha * (R - Q)
```

where `alpha = 1 / N(a)` gives the arithmetic mean of all rewards observed for that action.

A constant step size instead gives recent rewards more weight. This matters in a nonstationary environment: the sample average becomes increasingly slow to forget observations generated under an older reward distribution.

## Epsilon-greedy

With probability `1 - epsilon`, select a greedy action. With probability `epsilon`, explore uniformly.

This is deliberately simple. The interesting part is not that epsilon-greedy is sophisticated, but that persistent exploration can outperform a purely greedy strategy even when current estimates are reasonably good.

## Optimistic initialization

Starting all value estimates above plausible rewards makes a greedy learner initially curious: unvisited actions continue to look attractive until sampled.

The weakness is that this is a transient source of exploration. Once the optimism is corrected, there is no mechanism forcing renewed exploration after the environment changes.

## UCB

Upper-confidence-bound action selection adds an uncertainty bonus to the estimated value. Actions selected infrequently receive a larger bonus.

Unlike epsilon-greedy, exploration is directed toward actions whose estimates are comparatively uncertain rather than being uniformly random.

## Gradient bandits

Gradient bandits learn action preferences rather than reward estimates. A softmax converts preferences into a stochastic policy, and preferences are adjusted by stochastic gradient ascent on expected reward.

Using an average-reward baseline does not change the expected update direction, but it can reduce variance.

## Stationary vs nonstationary experiment

The important comparison for this repository is sample-average estimation against a constant step size.

Hypothesis: under gradual reward drift, constant-step-size epsilon-greedy should adapt faster because old rewards are exponentially discounted rather than receiving equal weight forever.

This is the first appearance of a broader question that will recur later: what should a learning rule remember, and what should it forget, when the world changes during the agent's lifetime?
