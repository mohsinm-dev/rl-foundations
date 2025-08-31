# Eligibility traces

An n-step method chooses one backup horizon in advance. Eligibility traces instead maintain a fading memory of recently visited states, allowing one TD error to update several earlier predictions.

For accumulating traces,

```text
e_t(s) = gamma * lambda * e_(t-1)(s) + 1[S_t = s]
```

and the TD error remains the ordinary one-step error:

```text
delta_t = R_(t+1) + gamma V(S_(t+1)) - V(S_t)
```

The value update applies that error to every state with non-zero eligibility:

```text
V(s) <- V(s) + alpha * delta_t * e_t(s)
```

## What lambda changes

`lambda = 0` removes the memory and recovers TD(0). Larger values keep credit alive for more preceding states. The backward view therefore gives an online mechanism related to mixing returns over many n-step horizons.

This matters because explicit n-step methods need a fixed horizon and delayed bookkeeping. Eligibility traces spread credit incrementally after every transition.

## Prediction experiment

The 19-state random walk compares several trace-decay settings with the same step size. The useful value of lambda is an empirical trade-off: longer traces can move information farther through a trajectory, but they also change the variance and scale of updates.

Questions to keep in mind:

- Why does `lambda = 0` exactly recover TD(0)?
- What information is stored by an eligibility trace?
- Why are traces reset at the start of an episodic task?
- How does the backward view relate to the n-step returns from the previous chapter?
