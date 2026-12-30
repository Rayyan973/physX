from dataclasses import replace
from typing import Callable

import torch

from diffphys.core.state import State

def semi_implicit_euler_step(
    state: State, force: torch.Tensor, masses: torch.Tensor, dt: torch.Tensor
) -> State:
    #use the updated velocity for the position step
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
    """Average the accelerations at both ends of the step."""
    force_t = force_fn(state)
    accel_t = force_t / masses.unsqueeze(-1)

    new_positions = state.positions + state.velocities * dt + 0.5 * accel_t * dt * dt

    #drag and damping also need a velocity at t+dt
    predicted_velocity = state.velocities + accel_t * dt
    predicted_state = replace(state, positions=new_positions, velocities=predicted_velocity)

    force_t1 = force_fn(predicted_state)
    accel_t1 = force_t1 / masses.unsqueeze(-1)
    new_velocities = state.velocities + 0.5 * (accel_t + accel_t1) * dt

    return replace(state, positions=new_positions, velocities=new_velocities)


INTEGRATORS = {
    "semi_implicit_euler": semi_implicit_euler_step,
    "velocity_verlet": velocity_verlet_step,
}
