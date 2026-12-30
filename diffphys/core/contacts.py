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
from diffphys.core.rigid_body import quat_to_rotmat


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
        1, torch.tensor([D - 1], device=positions.device), normal_force_mag.unsqueeze(-1)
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


def rigid_body_ground_contact(
    position: torch.Tensor,
    orientation: torch.Tensor,
    velocity: torch.Tensor,
    omega_body: torch.Tensor,
    contact_points_body: torch.Tensor,
    params: SimParams,
):
    """Soft penalty ground contact for a single rigid body, applied at each
    of K body-frame contact points (e.g. the two ends of a rod).

    Same smooth sigmoid-gated spring-damper model as ground_contact_force,
    but each contact point can generate a torque about the center of mass
    (offset contact point -> lever arm), not just a linear force. This is
    what lets a rod's initial angular velocity change which face it lands
    on.

    contact_points_body: [K, 3] offsets from the center of mass, in the
        body frame.

    Returns (force_world [3], torque_body [3]).
    """
    R = quat_to_rotmat(orientation)

    total_force = torch.zeros_like(position)
    total_torque_world = torch.zeros_like(position)

    for k in range(contact_points_body.shape[0]):
        offset_body = contact_points_body[k]
        offset_world = R @ offset_body
        point_world = position + offset_world
        point_velocity = velocity + torch.linalg.cross(R @ omega_body, offset_world)

        height = point_world[-1]
        v_normal = point_velocity[-1]

        penetration = params.ground_height - height
        activation = torch.sigmoid(params.contact_smoothing * penetration)
        normal_force_mag = activation * (
            params.contact_stiffness * penetration - params.contact_damping * v_normal
        )

        force_point = torch.zeros_like(position)
        force_point = force_point.index_copy(0, torch.tensor([2], device=position.device), normal_force_mag.unsqueeze(0))

        total_force = total_force + force_point
        total_torque_world = total_torque_world + torch.linalg.cross(offset_world, force_point)

    torque_body = R.T @ total_torque_world
    return total_force, torque_body
