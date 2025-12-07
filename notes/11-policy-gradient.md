# Policy-Gradient Methods

Value-based control learns action values and derives a policy from them. Policy-gradient methods instead parameterize the policy directly and adjust those parameters to increase expected return.

## REINFORCE

For a softmax policy with preference vector `theta`, the policy-gradient update uses

```text
theta <- theta + alpha * G_t * grad log pi(A_t | S_t, theta)
```

The short-corridor task is intentionally awkward for deterministic policies. One state reverses the meaning of left and right, while the policy representation is shared across all non-terminal states. Always moving right therefore loops between two states. A useful policy has to remain stochastic.

This makes the task a compact demonstration of an important difference from greedy value-based control: stochasticity can be part of the solution, not merely an exploration device used during training.

## Baselines

REINFORCE can have high variance because complete episodic returns multiply every policy-gradient term. Subtracting a baseline does not change the expected policy gradient as long as the baseline does not depend on the sampled action.

The second implementation learns a state-value baseline online and updates the policy using an advantage-like signal:

```text
advantage = G_t - baseline
```

The baseline changes variance, not the policy objective. This is the conceptual bridge from Monte Carlo policy gradients toward actor-critic methods, where a learned value function provides lower-variance bootstrapped estimates during interaction.

Questions to keep in mind:

- Why can the optimal policy in the short corridor be stochastic?
- Why does subtracting a state-dependent baseline leave the expected policy gradient unchanged?
- How does REINFORCE's full-return variance compare with TD-style actor-critic updates?
