# n-step temporal-difference methods

One-step TD uses a single reward before bootstrapping. Monte Carlo waits for the complete return. n-step methods sit between those two cases.

For state-value prediction, the n-step return is

```text
G_(t:t+n) = R_(t+1) + gamma R_(t+2) + ...
              + gamma^(n-1) R_(t+n)
              + gamma^n V(S_(t+n))
```

when the episode continues for at least `n` more transitions. If termination happens earlier, the return stops at the terminal reward and does not bootstrap.

The update is

```text
V(S_t) <- V(S_t) + alpha [G_(t:t+n) - V(S_t)]
```

## Why vary n?

The horizon changes how much an update depends on sampled rewards versus the learner's current estimate.

- `n = 1` is TD(0): frequent updates and heavy bootstrapping.
- Larger `n` uses more observed rewards before bootstrapping.
- An n-step return that reaches the end of the episode becomes a Monte Carlo return.

This gives a concrete way to study the bias-variance tradeoff instead of treating TD and Monte Carlo as unrelated algorithms.

## Random-walk experiment

The experiment uses a 19-state random walk so different backup lengths have room to behave differently. Each method starts from the same value estimates and is measured against the known value function.

Questions to keep in mind:

- Why is `n=1` exactly TD(0)?
- When does an n-step target stop bootstrapping entirely?
- Why can a larger `n` propagate a distant reward faster?
- Why might a very large `n` also increase variance?

## n-step SARSA

The same idea extends from state-value prediction to action-value control. n-step SARSA uses the actions actually selected by the behavior policy throughout the sampled segment, then bootstraps from `Q(S_(t+n), A_(t+n))` when the episode has not ended.

```text
Q(S_t, A_t) <- Q(S_t, A_t)
                 + alpha [G_(t:t+n) - Q(S_t, A_t)]
```

With `n=1`, this is ordinary SARSA. Increasing `n` lets a reward influence earlier state-action pairs sooner, but it also makes the target depend on a longer sampled trajectory.

The Cliff Walking experiment compares several backup horizons while keeping the behavior policy epsilon-greedy. The goal is not to pick a universal best `n`; it is to see how the update horizon changes learning speed and variability.

Questions to keep in mind:

- Why does `n=1` reproduce one-step SARSA exactly?
- Which actions appear in the bootstrapping target, and why does that keep the method on-policy?
- How does the useful backup horizon depend on reward delay and episode length?
- What would be needed to avoid storing an explicit fixed-length trajectory before each update?
