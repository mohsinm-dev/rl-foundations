# Dynamic programming

Dynamic programming assumes the transition model is known. That makes it a good
place to separate the mathematics of value functions from the sampling problems
that appear later in Monte Carlo and temporal-difference learning.

## Policy evaluation

For a fixed policy, the Bellman expectation equation is a system of equations.
Iterative policy evaluation solves it by repeatedly applying Bellman backups:

```text
V_{k+1}(s) = sum_a pi(a|s) sum_{s',r} p(s',r|s,a)
             [r + gamma V_k(s')]
```

This implementation uses synchronous sweeps: every update in sweep `k+1` reads
from the values produced by sweep `k`. The largest absolute change in a sweep is
tracked as a simple Bellman residual and iteration stops when it falls below a
small threshold.

For the equiprobable random policy in the 4x4 Gridworld, evaluation converges to
approximately

```text
  0  -14  -20  -22
-14  -18  -20  -20
-20  -20  -18  -14
-22  -20  -14    0
```

The numbers are negative because each transition costs one reward unit. A state
is valuable when termination can be reached in fewer expected steps.

The next step is policy improvement: use the evaluated value function to score
actions, make the policy greedy, and repeat.
