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

## Control with SARSA(lambda)

The same backward-view idea extends from state values to action values. SARSA(lambda) keeps an eligibility table over state-action pairs:

```text
e_t(S_t, A_t) <- e_t(S_t, A_t) + 1
```

and applies the on-policy SARSA error to every eligible pair:

```text
delta_t = R_(t+1) + gamma Q(S_(t+1), A_(t+1)) - Q(S_t, A_t)
Q(s, a) <- Q(s, a) + alpha * delta_t * e_t(s, a)
```

The traces then decay by `gamma * lambda`.

At `lambda = 0`, this is exactly one-step SARSA. Larger values let a reward or TD error affect state-action pairs visited earlier in the same trajectory without waiting for a fixed n-step horizon.

The Cliff Walking experiment compares several lambda values under the same epsilon-greedy behavior policy. As with n-step SARSA, longer credit assignment is not automatically better: the step size, exploration rate, and trace length interact.

Questions to keep in mind:

- Why does SARSA(lambda) remain on-policy?
- What changes if a state-action pair is visited repeatedly before its trace decays?
- How would replacing traces differ from accumulating traces?
- Why can large lambda require a smaller step size?
