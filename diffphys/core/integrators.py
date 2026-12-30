"""Time integrators: pure functions (state, forces, dt) -> new_state.

Two integrators are provided and selected via `SimParams.integrator`
(a string enum checked once in simulate.py's setup, not branched on inside
the hot loop with tensor-valued conditionals):

    "semi_implicit_euler" -- v_{t+1} = v_t + a*dt ; x_{t+1} = x_t + v_{t+1}*dt
    "velocity_verlet"     -- needs force at both t and t+dt; see below.

Both are dataclasses-in, dataclasses-out with no aliasing of input tensors
(so callers can keep referencing the old state safely) and both preserve
the autograd graph end to end.
"""

from dataclasses import replace
from typing import Callable

import torch

from diffphys.core.state import State


def semi_implicit_euler_step(state: State, force: torch.Tensor, masses: torch.Tensor, dt: torch.Tensor) -> State:
    """Symplectic (semi-implicit) Euler: update velocity first, then position
    using the NEW velocity. More stable for stiff spring/contact forces than
    explicit Euler.
    """
    accel = force / masses.unsqueeze(-1)
    new_velocities = state.velocities + accel * dt
    new_positions = state.positions + new_velocities * dt
    return replace(state, positions=new_positions, velocities=new_velocities)


def velocity_verlet_step(
    state: State,
    force_fn: Callable[[State], torch.Tensor],
    masses: torch.Tensor,
    dt: torch.Tensor,
) -> State:
    """Velocity Verlet: second-order accurate, needs the force function
    (not just a precomputed force tensor) because it evaluates forces at
    both the old and new positions.

        x_{t+1} = x_t + v_t*dt + 0.5*a_t*dt^2
        a_{t+1} = F(x_{t+1}) / m
        v_{t+1} = v_t + 0.5*(a_t + a_{t+1})*dt
    """
    force_t = force_fn(state)
    accel_t = force_t / masses.unsqueeze(-1)

    new_positions = state.positions + state.velocities * dt + 0.5 * accel_t * dt * dt
    #drag and damping also need a velocity at t+dt
    predicted_velocity = state.velocities + accel_t * dt
    mid_state = replace(state, positions=new_positions, velocities=predicted_velocity)

    force_t1 = force_fn(mid_state)
    accel_t1 = force_t1 / masses.unsqueeze(-1)

    new_velocities = state.velocities + 0.5 * (accel_t + accel_t1) * dt

    return replace(state, positions=new_positions, velocities=new_velocities)


INTEGRATORS = {
    "semi_implicit_euler": semi_implicit_euler_step,
    "velocity_verlet": velocity_verlet_step,
}
