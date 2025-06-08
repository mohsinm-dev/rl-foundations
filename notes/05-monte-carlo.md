# Monte Carlo methods

Dynamic programming assumes the transition model is available. Monte Carlo methods remove that assumption: values are estimated from sampled episodes instead of expected Bellman backups.

For a state visited at time `t`, the return is

```text
G_t = R_{t+1} + gamma R_{t+2} + gamma^2 R_{t+3} + ...
```

The first-visit estimator averages `G_t` only for the first occurrence of a state in each episode. With enough episodes, the sample average approaches the policy value.

## What changed from dynamic programming?

Dynamic programming computes an expectation over every possible next transition. Monte Carlo observes one trajectory and waits until the episode ends before updating.

That gives two important properties:

- no transition model is required;
- the target is an actual sampled return rather than a bootstrapped estimate.

The cost is that updates are delayed until the end of an episode and sampled returns can have high variance.

## Experiment

The Gridworld experiment follows the uniform random policy and compares first-visit Monte Carlo estimates with the value function obtained by exact iterative policy evaluation. The useful quantity is the RMSE between the sampled estimate and the exact value as the number of episodes grows.

## Questions

- Why does Monte Carlo not introduce bootstrap bias?
- How does return variance change with episode length?
- What happens when episodes are very long or the task never terminates?
- How can action values be learned well enough to improve the policy without a model?
