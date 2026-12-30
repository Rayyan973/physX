#forces on the particles, one row per particle

import torch

from diffphys.core.state import State, SimParams

def gravity_force(state: State, params: SimParams) -> torch.Tensor:
    g = params.gravity.to(state.positions.dtype)
    return state.masses.unsqueeze(-1) * g.unsqueeze(0)

def drag_force(state: State, params: SimParams) -> torch.Tensor:
    #linear drag
    return -params.drag_coeff * state.velocities

def spring_force(state: State, params: SimParams) -> torch.Tensor:
    #use the same force with opposite signs at the two ends
    total = torch.zeros_like(state.positions)
    if not params.springs:
        return total

    for i, j, rest_length, k in params.springs:
        delta = state.positions[j] - state.positions[i]
        dist = torch.linalg.norm(delta) + 1e-9
        direction = delta / dist
        stretch = dist - rest_length
        f = k * stretch * direction

        total = total.index_add(0, torch.tensor([i], device=f.device), f.unsqueeze(0))
        total = total.index_add(0, torch.tensor([j], device=f.device), -f.unsqueeze(0))

    return total

def total_external_force(state: State, params: SimParams) -> torch.Tensor:
    #contact is added separately
    f = gravity_force(state, params)
    f = f + drag_force(state, params)
    f = f + spring_force(state, params)
    return f
