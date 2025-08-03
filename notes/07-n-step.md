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
