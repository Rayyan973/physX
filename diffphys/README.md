# diffphys — Differentiable Rigid-Body Physics Engine

A rigid-body / particle physics simulator implemented as pure, differentiable
PyTorch tensor operations. Every simulation step is autograd-traceable
end-to-end (including ground contact / bounces), which makes it possible to
solve inverse problems — "what initial velocity lands the ball on this
target?", "what drag coefficient explains this trajectory?", "what angular
velocity makes this rod land flat?" — directly via gradient descent through
the simulator, instead of black-box search.

No physics engine dependency (no pymunk/pybullet/etc.) — the simulator
itself is the point.

## Module boundaries

```
diffphys/
  core/            simulation core: State/SimParams/Trajectory in, tensors out.
                    NO matplotlib, NO I/O, NO global state. This is the seam
                    a future web backend (FastAPI/Flask) calls directly.
    state.py         State, SimParams, Trajectory dataclasses (all tensors)
    integrators.py   semi-implicit Euler, velocity Verlet — pure fns
    forces.py        gravity, drag, spring — pure fns: (state, params) -> force
    contacts.py      soft penalty ground contact (particle + rigid body)
    rigid_body.py     quaternion math, Euler's rotation equation
    simulate.py      orchestrates a rollout: simulate(...) / simulate_rigid_body(...)

  inverse/         gradient-based (and baseline) inverse solvers.
                    Depends only on core/, never on viz/.
    losses.py        target_position_loss, trajectory_matching_loss
    solvers.py       solve_control (find init velocity), solve_system_id
                      (find a hidden parameter), clip_grad_norm_ utility
    baselines.py     random_search_control (same sim-eval budget, for a
                      fair comparison against the gradient method)

  viz/             matplotlib ONLY lives here. Functions take plain
                    tensors/arrays, never solver/simulator objects, so a
                    future web frontend can request the same data as JSON
                    and render it however it wants without touching this
                    code.
    plot_trajectory.py  static plots (2D path, position-vs-time, loss curve)
    animate.py          FuncAnimation-based rollout playback and
                        optimization-convergence animation

  validation/      assert-based tests, not eyeballed plots.
    test_analytical.py   sim vs. closed-form solutions (projectile range, SHM)
    test_gradients.py    autograd vs. finite-difference, no/single/multi bounce
    test_rigid_body.py   orientation-constant / angular-momentum / gradient checks

  demo/            end-to-end scripts, one per phase; write outputs (plots,
                    gifs) to demo/outputs/.
```

## The seam for a future web backend

`core/simulate.py` is the only file a web backend needs to import:

```python
from diffphys.core.state import State, default_sim_params
from diffphys.core.simulate import simulate

state = State(positions=..., velocities=..., masses=...)   # tensors from a request
params = default_sim_params(dt=0.01, gravity=(0, -9.81), ...)
trajectory = simulate(state, params, n_steps=300)           # Trajectory of tensors

# trajectory.positions.tolist() -> JSON-serializable, streamable frame by frame
```

`State`, `SimParams`, and `Trajectory` are plain dataclasses of tensors —
no hidden global state, no matplotlib, no side effects — so a backend can
construct them from a request body, call `simulate`/`simulate_rigid_body`,
and stream `trajectory.positions` (and `.orientations` for rigid bodies) to
a frontend as JSON, one frame at a time or all at once. The `viz/` module is
never imported by `core/` or `inverse/`, so none of that pulls matplotlib
into a server process. Inverse solves (`inverse/solvers.py`) work the same
way: they only need `State`/`SimParams` in and return plain-tensor history
objects out, so a "solve for initial velocity" API endpoint is a thin
wrapper around `solve_control`.

## The core design decision: soft contact

`core/contacts.py` implements ground contact as a **smooth, sigmoid-gated
spring-damper penalty force**, never a hard `if position < ground: flip
velocity` branch. A hard branch would make gradients zero, NaN, or
discontinuous across a bounce, which breaks every inverse problem that
needs to differentiate through a trajectory containing one. See
`validation/test_gradients.py` (particle) and
`validation/test_rigid_body.py` (rigid body) for finite-difference
verification that gradients survive bounces/impacts.

## Running things

```bash
# Phase 1: analytical validation (projectile range, SHM period)
python -m diffphys.validation.test_analytical

# Phase 2: finite-difference gradient checks (no/single/multi bounce)
python -m diffphys.validation.test_gradients

# Phase 4: rigid body sanity checks + gradient-through-contact check
python -m diffphys.validation.test_rigid_body

# or all of them via pytest
pytest diffphys/validation -q

# Demos (each writes plots/animations to diffphys/demo/outputs/)
python -m diffphys.demo.run_particle_demo
python -m diffphys.demo.run_bounce_inverse_demo   # control + random-search baseline
python -m diffphys.demo.run_sysid_demo            # recover a hidden drag coefficient
python -m diffphys.demo.run_rigid_body_demo       # toss + inverse solve for flat landing
```

## Notes on the current gradient windows

Both the bounce-control demo and the rigid-body inverse demo optimize over
a rollout window chosen to end *before* the soft contact fully damps the
system to its resting equilibrium. Once fully settled (ball at rest on the
ground, rod lying flat), the final state stops depending on the initial
condition being optimized — the gradient correctly goes to ~0 there because
that portion of state space genuinely isn't reachable-sensitive anymore, not
because of a differentiability bug. This is documented inline at each call
site where it matters (`demo/run_rigid_body_demo.py`,
`validation/test_rigid_body.py`).
