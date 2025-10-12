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
