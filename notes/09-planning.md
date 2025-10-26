# Planning and Dyna

Model-free methods update from real transitions only. Dyna adds a learned model and uses that model to generate extra updates between interactions with the real environment.

## Dyna-Q

After a real transition `(S, A, R, S')`, Dyna-Q does three things:

```text
1. update Q from the real transition
2. store the transition in a model
3. sample stored transitions and update Q again
```

The real and simulated updates use the same Q-learning backup. Planning therefore changes how much learning is extracted from experience, not the form of the value update.

With zero planning steps, the implementation reduces to ordinary one-step Q-learning. Increasing the number of planning steps reuses observed transitions and can reduce the amount of real interaction required to find a short path through the maze.

The model here is deliberately simple and deterministic: each observed `(state, action)` pair stores its most recently observed outcome. This keeps the planning mechanism visible before introducing uncertainty or learned function approximators.

Questions to keep in mind:

- When is simulated experience as useful as real experience?
- What happens when the learned model becomes stale because the world changes?
- How should planning decide which model transitions deserve updates first?

## Dyna-Q+ in a changing world

Ordinary Dyna-Q can fail when its model is correct about the past but stale about the present. If an action has not been tried for a long time, the model contains no evidence that its outcome may have changed.

Dyna-Q+ addresses this with an exploration bonus during planning:

```text
bonus = kappa * sqrt(time since action was last tried)
```

The bonus does not change rewards from the real environment. It changes simulated planning targets so actions that have gone untested for a long time become worth reconsidering.

The changing-maze experiment begins with a barrier that forces a long route. Later the barrier moves and opens a direct shortcut. Ordinary Dyna-Q tends to keep exploiting the route represented in its model. Dyna-Q+ revisits stale actions and discovers the new path sooner.

This is an early example of a recurring continual-learning problem: useful knowledge must persist, but old knowledge must not prevent the agent from detecting that the world changed.
