#particle and single body rollouts

from typing import Tuple

import torch
import torch.utils.checkpoint as torch_checkpoint

from diffphys.core.state import State, SimParams, Trajectory
from diffphys.core.forces import total_external_force
from diffphys.core.contacts import ground_contact_force, rigid_body_ground_contact
from diffphys.core.integrators import semi_implicit_euler_step, velocity_verlet_step
from diffphys.core.rigid_body import euler_angular_acceleration, integrate_quaternion

def combined_force(state: State, params: SimParams) -> torch.Tensor:
    return total_external_force(state, params) + ground_contact_force(state, params)

def _single_step(state: State, params: SimParams) -> State:
    if params.integrator == "semi_implicit_euler":
        force = combined_force(state, params)
        return semi_implicit_euler_step(state, force, state.masses, params.dt)

    if params.integrator == "velocity_verlet":
        def force_fn(s):
            return combined_force(s, params)

        return velocity_verlet_step(state, force_fn, state.masses, params.dt)

    raise ValueError(f"Unknown integrator: {params.integrator}")

def _run_segment(
    positions: torch.Tensor,
    velocities: torch.Tensor,
    masses: torch.Tensor,
    params: SimParams,
    n_steps: int,
) -> Tuple[torch.Tensor, ...]:
    #save the post-step rows and pass the last state to the next segment
    state = State(positions=positions, velocities=velocities, masses=masses)
    pos_hist = []
    vel_hist = []

    for _ in range(n_steps):
        state = _single_step(state, params)
        pos_hist.append(state.positions)
        vel_hist.append(state.velocities)

    return state.positions, state.velocities, torch.stack(pos_hist), torch.stack(vel_hist)

def _check_inputs(state: State, params: SimParams, n_steps: int):
    if type(n_steps) is not int or n_steps <= 0:
        raise ValueError("n_steps must be a positive integer")
    if params.dt.ndim or not torch.isfinite(params.dt) or params.dt <= 0:
        raise ValueError("dt must be a finite positive scalar")

    if state.positions.ndim != 2 or not state.positions.numel():
        raise ValueError("positions must have shape [N, D]")
    n, dim = state.positions.shape
    if state.velocities.shape != state.positions.shape:
        raise ValueError("velocities must match positions")
    if state.masses.shape != (n,) or not (state.masses > 0).all():
        raise ValueError("masses must have N positive entries")
    if params.gravity.shape != (dim,):
        raise ValueError("gravity must have D components")

    for values in (state.positions, state.velocities, state.masses, params.gravity):
        if not torch.isfinite(values).all():
            raise ValueError("state and gravity must be finite")
    for value in (params.drag_coeff, params.ground_height, params.contact_stiffness,
                  params.contact_damping, params.contact_smoothing):
        if value.ndim or not torch.isfinite(value):
            raise ValueError("force parameters must be finite scalars")

def simulate(initial_state: State, params: SimParams, n_steps: int) -> Trajectory:
    """Return n_steps of particle motion. Checkpointing recomputes steps during backprop."""
    _check_inputs(initial_state, params, n_steps)
    segments = params.checkpoint_segments
    if params.checkpoint and (type(segments) is not int or segments <= 0):
        raise ValueError("checkpoint_segments must be a positive integer")

    positions = initial_state.positions
    velocities = initial_state.velocities
    masses = initial_state.masses

    if params.springs:
        n = len(masses)
        for i, j, rest_length, k in params.springs:
            if not (0 <= i < n and 0 <= j < n) or i == j:
                raise ValueError("spring endpoints must be distinct particle indices")
            if rest_length < 0 or k < 0:
                raise ValueError("spring length and stiffness must be nonnegative")

    if not params.checkpoint or n_steps < segments:
        _, _, pos_hist, vel_hist = _run_segment(positions, velocities, masses, params, n_steps)
        return Trajectory(positions=pos_hist, velocities=vel_hist)

    #split the extra steps between the first few segments
    base, remainder = divmod(n_steps, segments)

    pos_chunks = []
    vel_chunks = []
    for i in range(segments):
        steps = base + (1 if i < remainder else 0)
        #keep this step count when backward runs the segment again
        positions, velocities, pos_hist, vel_hist = torch_checkpoint.checkpoint(
            lambda p, v, s=steps: _run_segment(p, v, masses, params, s),
            positions,
            velocities,
            use_reentrant=False,
        )
        pos_chunks.append(pos_hist)
        vel_chunks.append(vel_hist)

    return Trajectory(positions=torch.cat(pos_chunks), velocities=torch.cat(vel_chunks))

def _rigid_body_step(
    position: torch.Tensor,
    velocity: torch.Tensor,
    orientation: torch.Tensor,
    omega_body: torch.Tensor,
    mass: torch.Tensor,
    inertia_tensor: torch.Tensor,
    contact_points_body: torch.Tensor,
    params: SimParams,
):
    #step the centre of mass in world coordinates and angular velocity in body coordinates
    gravity = mass * params.gravity
    drag = -params.drag_coeff * velocity
    contact, torque_body = rigid_body_ground_contact(
        position, orientation, velocity, omega_body, contact_points_body, params
    )
    force = gravity + drag + contact

    accel = force / mass
    new_velocity = velocity + accel * params.dt
    new_position = position + new_velocity * params.dt

    omega_dot = euler_angular_acceleration(omega_body, inertia_tensor, torque_body)
    new_omega = omega_body + omega_dot * params.dt
    new_orientation = integrate_quaternion(orientation, new_omega, params.dt)

    return new_position, new_velocity, new_orientation, new_omega

def simulate_rigid_body(
    initial_state: State, params: SimParams, n_steps: int, contact_points_body: torch.Tensor
) -> Trajectory:
    """Simulate one body with contact offsets of shape [K, 3] in its local frame."""
    _check_inputs(initial_state, params, n_steps)
    if initial_state.positions.shape != (1, 3):
        raise ValueError("expected one 3D rigid body")
    if params.integrator != "semi_implicit_euler":
        raise ValueError("rigid body simulation requires semi_implicit_euler")
    if contact_points_body.ndim != 2 or contact_points_body.shape[1] != 3:
        raise ValueError("contact points must have shape [K, 3]")

    position = initial_state.positions[0]
    velocity = initial_state.velocities[0]
    mass = initial_state.masses[0]
    orientation = initial_state.orientation
    omega_body = initial_state.angular_velocity
    inertia_tensor = params.inertia_tensor

    if orientation is None or orientation.shape != (4,) or not orientation.norm() > 0:
        raise ValueError("expected a nonzero rigid body quaternion")
    if omega_body is None or omega_body.shape != (3,):
        raise ValueError("expected a rigid body angular velocity with 3 components")
    if inertia_tensor is None or inertia_tensor.shape != (3, 3):
        raise ValueError("expected a 3 by 3 inertia tensor")
    for values in (contact_points_body, orientation, omega_body, inertia_tensor):
        if not torch.isfinite(values).all():
            raise ValueError("rigid body inputs must be finite")

    pos_hist, vel_hist, orient_hist, omega_hist = [], [], [], []

    for _ in range(n_steps):
        position, velocity, orientation, omega_body = _rigid_body_step(
            position, velocity, orientation, omega_body, mass, inertia_tensor,
            contact_points_body, params,
        )
        pos_hist.append(position)
        vel_hist.append(velocity)
        orient_hist.append(orientation)
        omega_hist.append(omega_body)

    return Trajectory(
        positions=torch.stack(pos_hist).unsqueeze(1),
        velocities=torch.stack(vel_hist).unsqueeze(1),
        orientations=torch.stack(orient_hist),
        angular_velocities=torch.stack(omega_hist),
    )
