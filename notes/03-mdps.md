# Finite Markov decision processes

A bandit only needs an action and a reward. An MDP adds state and delayed
consequences: an action changes what the agent can encounter next.

At time `t` the interaction is

```text
S_t -> A_t -> R_{t+1}, S_{t+1}
```

For a finite MDP the environment is described by

```text
p(s', r | s, a)
```

which is the probability of seeing next state `s'` and reward `r` after taking
action `a` in state `s`.

## Return

For an episodic task, the return from time `t` is

```text
G_t = R_{t+1} + gamma R_{t+2} + gamma^2 R_{t+3} + ...
```

`gamma` controls how strongly later rewards contribute. In the small episodic
Gridworld used here, `gamma = 1` is well behaved because every proper policy can
terminate.

## Policy and value

A policy specifies action probabilities conditioned on state:

```text
pi(a | s)
```

The state-value function is the expected return when starting in `s` and then
following `pi`:

```text
v_pi(s) = E_pi[G_t | S_t = s]
```

The useful step is to write the same expectation recursively:

```text
v_pi(s) = sum_a pi(a|s) sum_{s',r} p(s',r|s,a)
          [r + gamma v_pi(s')]
```

That is the Bellman expectation equation. Dynamic programming will turn this
identity into an iterative computation.

## Gridworld conventions

The repository uses the 4x4 example from Sutton & Barto:

- states are row-major integers `0..15`
- states `0` and `15` are terminal
- each non-terminal step gives reward `-1`
- moving into a wall leaves the state unchanged
- terminal states are absorbing with zero reward afterwards

The environment exposes its transition distribution directly rather than hiding
it behind a simulation API. That keeps the model `p(s', r | s, a)` visible while
learning the finite-MDP formulation.
