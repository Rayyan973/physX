"""Force functions: pure functions of (state, params) -> force tensor [N, D].

No branching on tensor values, no in-place mutation of the input state.
"""

import torch

from diffphys.core.state import State, SimParams


def gravity_force(state: State, params: SimParams) -> torch.Tensor:
    """Constant gravitational force per particle: F = m * g."""
    g = params.gravity.to(state.positions.dtype)
    return state.masses.unsqueeze(-1) * g.unsqueeze(0)


def drag_force(state: State, params: SimParams) -> torch.Tensor:
    """Linear (Stokes) drag: F = -k * v."""
    return -params.drag_coeff * state.velocities


def spring_force(state: State, params: SimParams) -> torch.Tensor:
    """Hooke's law spring force for each (i, j, rest_length, k) in params.springs.

    Returns a [N, D] tensor of accumulated spring forces on every particle.
    Fully vectorized across the spring list (springs list itself is static
    Python structure defining topology, not tensor values, so this is fine
    to loop over in Python -- the per-spring math is what needs autograd).
    """
    N, D = state.positions.shape
    total = torch.zeros_like(state.positions)
    if not params.springs:
        return total
    for (i, j, rest_length, k) in params.springs:
        delta = state.positions[j] - state.positions[i]
        dist = torch.linalg.norm(delta) + 1e-9
        direction = delta / dist
        stretch = dist - rest_length
        f = k * stretch * direction
        total = total.index_add(0, torch.tensor([i], device=f.device), f.unsqueeze(0))
        total = total.index_add(0, torch.tensor([j], device=f.device), -f.unsqueeze(0))
    return total


def total_external_force(state: State, params: SimParams) -> torch.Tensor:
    """Sum of gravity + drag + spring forces (contacts handled separately)."""
    f = gravity_force(state, params)
    f = f + drag_force(state, params)
    f = f + spring_force(state, params)
    return f
