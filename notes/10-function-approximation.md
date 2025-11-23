# Function Approximation

Tabular methods store one independent estimate for every state or state-action pair. That stops being practical when the state space is very large or continuous.

Linear function approximation replaces a table with a feature vector `x(s)` and weights `w`:

```text
V_hat(s, w) = w^T x(s)
```

The value estimate now generalizes: changing one weight can affect many states that share the same feature.

## Semi-gradient TD

For a linear value function, the gradient with respect to the weights is simply the feature vector. The one-step update is

```text
delta = R_{t+1} + gamma V_hat(S_{t+1}, w) - V_hat(S_t, w)
w <- w + alpha * delta * x(S_t)
```

It is called a semi-gradient method because the bootstrapped target also depends on the current weights, but the update treats that target as fixed.

## State aggregation

The first approximation experiment groups neighboring random-walk states and gives each group one shared feature. With fewer groups there are fewer parameters, but states inside a group are forced to share one value. Increasing the number of groups reduces approximation bias until one-hot features recover the tabular representation.

The one-hot regression test is important: with one feature per state, semi-gradient TD is exactly the same algorithm as tabular TD(0). Function approximation is therefore a change in representation, not a completely unrelated learning rule.

Questions to keep in mind:

- What information should a useful representation preserve for prediction and control?
- When does generalization help sample efficiency, and when does interference hurt learning?
- What changes when the features themselves are learned rather than fixed?

## Control with tile coding

Prediction on a small random walk can still use a finite feature matrix. Mountain Car makes the motivation for approximation harder to avoid: position and velocity are continuous, so a table would require arbitrary discretization.

Tile coding overlays several offset grids across the continuous state space. Each tiling activates one feature, so nearby states share some but not all active features. The action is included in the feature index, producing a linear action-value estimate

```text
Q_hat(s, a, w) = sum of weights for active tiles of (s, a)
```

Semi-gradient SARSA uses the same on-policy TD target as tabular SARSA, but updates all active weights:

```text
delta = R + gamma Q_hat(S', A', w) - Q_hat(S, A, w)
w_i <- w_i + (alpha / number_of_tilings) * delta
```

The Mountain Car experiment is the first task in this repository where generalization across continuous states is necessary for practical learning. The representation is still fixed by hand; later research questions can ask how an agent should learn useful representations online.
