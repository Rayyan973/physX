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
from diffphys.core.contacts import ground_contact_force
from diffphys.core.integrators import semi_implicit_euler_step, velocity_verlet_step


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


def simulate(initial_state: State, params: SimParams, n_steps: int) -> Trajectory:
    """Roll out the simulation for n_steps and return the full trajectory.

    If params.checkpoint is True, the rollout is split into
    params.checkpoint_segments chunks, each wrapped in
    torch.utils.checkpoint.checkpoint, trading recomputation for reduced
    peak memory on long rollouts (>200 steps). This is a pure flag toggle:
    the non-checkpointed and checkpointed code paths produce numerically
    identical trajectories.
    """
    positions = initial_state.positions
    velocities = initial_state.velocities
    masses = initial_state.masses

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
