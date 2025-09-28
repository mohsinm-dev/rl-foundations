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

## Control with action values

Prediction assumes the policy is fixed. Control instead estimates `q(s, a)` and uses those action values to improve the policy.

A purely greedy policy can stop exploring too early, so the implementation keeps the behavior policy epsilon-soft. Most probability goes to actions with the largest current value estimate, while every action retains non-zero probability.

The loop is:

```text
sample episode
-> compute first-visit state-action returns
-> update Q(s, a) with a sample average
-> make visited states epsilon-greedy with respect to Q
-> repeat
```

This is the first point in the repository where the agent changes its own behavior using experience rather than evaluating a policy chosen in advance.

### Exploration is part of the algorithm

The epsilon-soft policy is not just an implementation detail. Without continued exploration, action values for untried actions cannot improve, and an early noisy estimate can permanently remove a useful action from consideration.

## Off-policy prediction

On-policy Monte Carlo evaluates the same policy that generates experience. Off-policy learning separates those roles:

- the **behavior policy** generates episodes;
- the **target policy** is the policy being evaluated.

For a trajectory suffix beginning at time `t`, importance sampling corrects for that mismatch with

```text
W_t = product_{k=t}^{T-1} pi(A_k | S_k) / b(A_k | S_k)
```

The behavior policy must assign non-zero probability to every action that the target policy can take. Without that coverage condition, a target trajectory may be impossible to observe under the behavior policy.

Ordinary importance sampling averages `W_t G_t`. It is unbiased but can have high variance because a product of probability ratios can become very large. Weighted importance sampling normalizes by the observed weights. It is biased for finite samples but is often substantially more stable.

The Gridworld experiment keeps the target policy deterministic and samples from an epsilon-soft version of it. This makes the source of each importance ratio explicit while keeping episode lengths short enough to inspect.
