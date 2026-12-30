# Simulation and solver guide

[Setup, quick example and measured results](../README.md)

## Rollouts

`core/state.py` defines the `State`, `SimParams` and `Trajectory` dataclasses.
Use floating-point tensors on the same device with matching precision.
Pass a positive step count, a positive time step and finite, positive masses.

- `core.simulate.simulate(state, params, n_steps)` takes positions and velocities
  of shape `[N, D]`, masses `[N]` and gravity `[D]`. Positions and velocities
  in the result have shape `[n_steps, N, D]`. Row zero follows the first update.
- `core/forces.py` adds gravity, linear drag and optional Hooke springs. Each
  spring is `(i, j, rest_length, stiffness)` with zero-based particle indices.
  `core/integrators.py` provides semi-implicit Euler (default) and velocity
  Verlet. For drag and damping, Verlet predicts the end velocity before
  evaluating the second force.
- Set `params.checkpoint = True` and choose a positive `checkpoint_segments`
  to recompute particle steps in the backward pass. The output still holds
  the full trajectory. Keep inputs unchanged until backpropagation finishes.
- `core.simulate.simulate_rigid_body(state, params, n_steps, contact_points_body)`
  uses semi-implicit Euler for one body. Supply `[1, 3]` positions and velocities,
  one mass, a unit quaternion `[w, x, y, z]`, body-frame angular velocity `[3]`,
  a positive definite `params.inertia_tensor` of shape `[3, 3]`, and local contact
  offsets `[K, 3]`. Orientations map body coordinates to world coordinates.
  The result includes `orientations [T, 4]` and `angular_velocities [T, 3]`.
  `core/rigid_body.py` includes rod and box inertia helpers.

## Ground contact

The last coordinate points up (y in 2D, z in 3D). In `core/contacts.py` the
normal force at a particle or rigid contact point is

```text
depth = ground_height - height
gate = sigmoid(contact_smoothing * depth)
force = gate * (contact_stiffness * depth - contact_damping * normal_velocity)
```

This smooth penalty lets gradients pass through impacts. Expect small
penetrations and some attraction near the surface. Stiff contact needs short
steps. Check convergence with a smaller time step when changing the physical
parameters. Damping controls rebound. The reserved `restitution` field has
no effect. Only the ground plane is supported.

## Inverse problems

`inverse/solvers.py` uses Adam through the full rollout. Both solvers accept
optional gradient clipping. History entry `i` records what was evaluated at
that iteration, before the optimizer changes the variable.

- `solve_control` fits initial velocities for a chosen particle's final target.
  Histories contain the losses, launch velocities and detached position paths.
  `inverse/baselines.py` supplies `random_search_control` for comparison.
- `solve_system_id` fits one scalar to observations of shape `[T, N, D]`.
  Choose `dt`, `drag_coeff`, `ground_height`, `contact_stiffness`,
  `contact_damping` or `contact_smoothing`. Use an identifiable parameter
  and a stable starting guess. Adam is unconstrained and can leave the
  physical range. The demo verifies drag recovery on synthetic data.
- `inverse/losses.py` computes mean squared error over a target position
  or a complete position history. The rod demo fits angular velocity
  directly using orientation error against the identity quaternion.

After settling, the final height can lose sensitivity to the launch velocity.
The bounce demo uses this regime to aim horizontally. The rod fit ends near
impact while the orientation still responds to spin. To test the normal
force directly, the vertical gradient checks count crossings and compare
autograd with central differences before the signal vanishes.

## Validation and reuse

Run these from the project root for individual numerical diagnostics.

```bash
python -m diffphys.validation.test_analytical
python -m diffphys.validation.test_gradients
python -m diffphys.validation.test_rigid_body
python -m pytest diffphys/validation -q
```

The simulator and inverse solvers have no plotting or file I/O dependencies.
A future backend can serialize `traj.positions.detach().cpu().tolist()`
and the orientation history for a frontend. The existing `viz/` functions
accept tensors or arrays and use Matplotlib for static plots, rollout playback
and optimization animations. The four commands in the [root README](../README.md)
write their outputs locally.
