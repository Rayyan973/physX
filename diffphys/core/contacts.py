"""Differentiable contact forces.

The single most important file in the project: ground contact must be a
SOFT penalty spring-damper, activated by a smooth sigmoid of penetration
depth, never a hard `if position < ground: flip velocity` branch. A hard
branch would make the trajectory non-differentiable (or give a zero/
piecewise-constant gradient) across a bounce, which breaks every inverse
problem downstream.

Model (per particle, along the last spatial axis == "up"):
    penetration = ground_height - y          # >0 means below the ground plane
    activation  = sigmoid(smoothing * penetration)   # in (0, 1), smooth gate
    v_n         = velocity along the up-axis
    F_n         = activation * (stiffness * penetration - damping * v_n)

`activation` and `penetration` both vanish smoothly as the particle moves
away from the ground, so F_n -> 0 continuously (no discontinuity), while
near/inside the ground it behaves like a damped spring pushing the particle
back out. Increasing `smoothing` sharpens the transition toward a hard
contact; decreasing it widens the region over which gradients are well
behaved (useful if finite-difference checks show poor gradient quality).
"""

import torch

from diffphys.core.state import State, SimParams


def ground_contact_force(state: State, params: SimParams) -> torch.Tensor:
    """Soft penalty contact force against a ground plane at params.ground_height.

    The ground plane is the hyperplane orthogonal to the last coordinate
    axis (y in 2D, z in 3D). Returns a [N, D] force tensor.
    """
    positions = state.positions
    velocities = state.velocities
    N, D = positions.shape

    height = positions[:, -1]
    v_normal = velocities[:, -1]

    penetration = params.ground_height - height  # >0 => penetrating
    activation = torch.sigmoid(params.contact_smoothing * penetration)

    normal_force_mag = activation * (
        params.contact_stiffness * penetration - params.contact_damping * v_normal
    )

    force = torch.zeros_like(positions)
    force = force.index_copy(
        1, torch.tensor([D - 1]), normal_force_mag.unsqueeze(-1)
    )

    # Smooth Coulomb-like tangential friction, gated by the same activation
    # and by the (softplus-smoothed, always >=0) normal force magnitude, so
    # friction only acts while in smooth "contact" and never flips sign
    # discontinuously.
    friction_coeff = getattr(params, "friction_coeff", None)
    if friction_coeff is not None and D >= 2:
        tangential_v = velocities.clone()
        tangential_v[:, -1] = 0.0
        speed = torch.linalg.norm(tangential_v, dim=-1, keepdim=True) + 1e-6
        normal_mag_pos = torch.nn.functional.softplus(normal_force_mag).unsqueeze(-1)
        friction_force = -activation.unsqueeze(-1) * friction_coeff * normal_mag_pos * (
            tangential_v / speed
        )
        force = force + friction_force

    return force
