#particle state and rollout data

from dataclasses import dataclass, replace
from typing import Optional

import torch


@dataclass
class State:
    """Positions and velocities have shape [N, D], masses have shape [N]."""

    positions: torch.Tensor
    velocities: torch.Tensor
    masses: torch.Tensor
    orientation: Optional[torch.Tensor] = None #[4] quaternion (w, x, y, z)
    angular_velocity: Optional[torch.Tensor] = None #[3]

    def detach(self) -> "State":
        fields = {
            "positions": self.positions.detach(),
            "velocities": self.velocities.detach(),
            "masses": self.masses.detach(),
        }

        if self.orientation is not None:
            fields["orientation"] = self.orientation.detach()
        if self.angular_velocity is not None:
            fields["angular_velocity"] = self.angular_velocity.detach()

        return replace(self, **fields)


@dataclass
class SimParams:
    """Tensor parameters can take part in autograd. Springs use fixed particle indices."""

    dt: torch.Tensor
    gravity: torch.Tensor #[D]
    drag_coeff: torch.Tensor
    ground_height: torch.Tensor
    contact_stiffness: torch.Tensor #scalar (spring constant k)
    contact_damping: torch.Tensor #scalar (damper constant c)
    contact_smoothing: torch.Tensor #scalar, controls sigmoid sharpness
    restitution: Optional[torch.Tensor] = None #reserved, the penalty model uses damping
    integrator: str = "semi_implicit_euler" #or velocity_verlet
    springs: Optional[list] = None #list of (i, j, rest_length, k) tuples
    inertia_tensor: Optional[torch.Tensor] = None #[3, 3] in the body frame
    checkpoint: bool = False #use torch.utils.checkpoint for long rollouts
    checkpoint_segments: int = 10

def default_sim_params(
    dt: float = 0.01,
    gravity=(0.0, -9.81),
    drag_coeff: float | torch.Tensor = 0.0,
    ground_height: float = 0.0,
    contact_stiffness: float = 3000.0,
    contact_damping: float = 50.0,
    contact_smoothing: float = 200.0,
    integrator: str = "semi_implicit_euler",
    springs=None,
    device=None,
    dtype=torch.float32,
) -> SimParams:
    return SimParams(
        dt=torch.as_tensor(dt, dtype=dtype, device=device),
        gravity=torch.as_tensor(gravity, dtype=dtype, device=device),
        drag_coeff=torch.as_tensor(drag_coeff, dtype=dtype, device=device),
        ground_height=torch.as_tensor(ground_height, dtype=dtype, device=device),
        contact_stiffness=torch.as_tensor(contact_stiffness, dtype=dtype, device=device),
        contact_damping=torch.as_tensor(contact_damping, dtype=dtype, device=device),
        contact_smoothing=torch.as_tensor(contact_smoothing, dtype=dtype, device=device),
        integrator=integrator,
        springs=springs,
    )


@dataclass
class Trajectory:
    """Step i stores the state at (i+1)*dt. Positions and velocities have shape [T, N, D]."""

    positions: torch.Tensor
    velocities: torch.Tensor
    orientations: Optional[torch.Tensor] = None
    angular_velocities: Optional[torch.Tensor] = None
