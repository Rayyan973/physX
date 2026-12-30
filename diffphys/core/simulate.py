"""Orchestrates a full simulation rollout.

    simulate(initial_state, params, n_steps) -> Trajectory

This is the seam a future web backend calls directly: State/SimParams in,
Trajectory (plain tensors) out. No matplotlib, no I/O, no global state.
"""

from dataclasses import replace
from typing import Tuple

import torch
import torch.utils.checkpoint as torch_checkpoint

from diffphys.core.state import State, SimParams, Trajectory
from diffphys.core.forces import total_external_force
from diffphys.core.contacts import ground_contact_force, rigid_body_ground_contact
from diffphys.core.integrators import semi_implicit_euler_step, velocity_verlet_step
from diffphys.core.rigid_body import euler_angular_acceleration, integrate_quaternion


def combined_force(state: State, params: SimParams) -> torch.Tensor:
    """Sum of all force contributions: external (gravity/drag/spring) + contact."""
    return total_external_force(state, params) + ground_contact_force(state, params)


def _single_step(state: State, params: SimParams) -> State:
    if params.integrator == "semi_implicit_euler":
        force = combined_force(state, params)
        return semi_implicit_euler_step(state, force, state.masses, params.dt)
    elif params.integrator == "velocity_verlet":
        force_fn = lambda s: combined_force(s, params)
        return velocity_verlet_step(state, force_fn, state.masses, params.dt)
    else:
        raise ValueError(f"Unknown integrator: {params.integrator}")


def _run_segment(
    positions: torch.Tensor,
    velocities: torch.Tensor,
    masses: torch.Tensor,
    params: SimParams,
    n_steps: int,
) -> Tuple[torch.Tensor, ...]:
    """Run n_steps of the integrator starting from (positions, velocities),
    returning (final_positions, final_velocities, pos_history, vel_history)
    where *_history is [n_steps, N, D] (one entry per step, post-update).

    This is the unit that gets wrapped in torch.utils.checkpoint when
    params.checkpoint=True: it recomputes its internal steps on the backward
    pass instead of keeping every intermediate activation in memory, bounding
    peak memory for long rollouts.
    """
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
    """Roll out the simulation for n_steps and return the full trajectory.

    If params.checkpoint is True, the rollout is split into
    params.checkpoint_segments chunks, each wrapped in
    torch.utils.checkpoint.checkpoint, trading recomputation for reduced
    peak memory on long rollouts (>200 steps). This is a pure flag toggle:
    the non-checkpointed and checkpointed code paths produce numerically
    identical trajectories.
    """
    _check_inputs(initial_state, params, n_steps)
    if params.checkpoint and (type(params.checkpoint_segments) is not int or params.checkpoint_segments <= 0):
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

    if not params.checkpoint or n_steps < params.checkpoint_segments:
        _, _, pos_hist, vel_hist = _run_segment(positions, velocities, masses, params, n_steps)
        return Trajectory(positions=pos_hist, velocities=vel_hist)

    segments = params.checkpoint_segments
    base = n_steps // segments
    remainder = n_steps % segments
    segment_sizes = [base + (1 if i < remainder else 0) for i in range(segments)]
    segment_sizes = [s for s in segment_sizes if s > 0]

    pos_chunks = []
    vel_chunks = []
    for steps in segment_sizes:
        positions, velocities, pos_hist, vel_hist = torch_checkpoint.checkpoint(
            lambda p, v, s=steps: _run_segment(p, v, masses, params, s),
            positions,
            velocities,
            use_reentrant=False,
        )
        pos_chunks.append(pos_hist)
        vel_chunks.append(vel_hist)

    return Trajectory(positions=torch.cat(pos_chunks, dim=0), velocities=torch.cat(vel_chunks, dim=0))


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
    """One semi-implicit-Euler step for a single rigid body: linear motion
    of the center of mass plus orientation via Euler's rotation equation.
    Fully differentiable, no tensor-valued branching.
    """
    F_gravity = mass * params.gravity
    F_drag = -params.drag_coeff * velocity
    F_contact, torque_body = rigid_body_ground_contact(
        position, orientation, velocity, omega_body, contact_points_body, params
    )
    F_total = F_gravity + F_drag + F_contact

    accel = F_total / mass
    new_velocity = velocity + accel * params.dt
    new_position = position + new_velocity * params.dt

    omega_dot = euler_angular_acceleration(omega_body, inertia_tensor, torque_body)
    new_omega = omega_body + omega_dot * params.dt
    new_orientation = integrate_quaternion(orientation, new_omega, params.dt)

    return new_position, new_velocity, new_orientation, new_omega


def simulate_rigid_body(
    initial_state: State, params: SimParams, n_steps: int, contact_points_body: torch.Tensor
) -> Trajectory:
    """Roll out a single rigid body (center-of-mass position/velocity plus
    quaternion orientation/angular velocity) for n_steps. Same State/
    SimParams/Trajectory seam as `simulate`, extended with the rigid-body
    fields. `contact_points_body` is [K, 3]: static body-frame offsets
    (e.g. a rod's two endpoints) used for ground contact.
    """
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
