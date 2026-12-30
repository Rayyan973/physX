#use a sigmoid to turn on the spring and damper near the ground
#higher smoothing makes the transition sharper

import torch

from diffphys.core.state import State, SimParams
from diffphys.core.rigid_body import quat_to_rotmat

def ground_contact_force(state: State, params: SimParams) -> torch.Tensor:
    """The last axis points up (y in 2D, z in 3D)."""
    positions = state.positions
    velocities = state.velocities
    dim = positions.shape[1]

    height = positions[:, -1]
    v_normal = velocities[:, -1]

    penetration = params.ground_height - height #positive below ground
    activation = torch.sigmoid(params.contact_smoothing * penetration)

    normal_force_mag = activation * (
        params.contact_stiffness * penetration - params.contact_damping * v_normal
    )

    force = torch.zeros_like(positions)
    force = force.index_copy(
        1, torch.tensor([dim-1], device=positions.device), normal_force_mag.unsqueeze(-1)
    )

    #softplus keeps the friction magnitude positive as contact fades
    friction_coeff = getattr(params, "friction_coeff", None)
    if friction_coeff is not None and dim >= 2:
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
    """Return world force and body torque for K contact offsets of shape [K, 3]."""
    R = quat_to_rotmat(orientation)

    total_force = torch.zeros_like(position)
    total_torque_world = torch.zeros_like(position)

    for offset_body in contact_points_body:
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
        force_point = force_point.index_copy(
            0, torch.tensor([2], device=position.device), normal_force_mag.unsqueeze(0)
        )

        total_force = total_force + force_point
        total_torque_world = total_torque_world + torch.linalg.cross(offset_world, force_point)

    #Euler's equation uses torque in the body frame
    torque_body = R.T @ total_torque_world
    return total_force, torque_body
