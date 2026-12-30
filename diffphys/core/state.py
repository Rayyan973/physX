"""State and parameter containers for the differentiable physics engine.

These are plain dataclasses of tensors with no hidden global state, no I/O,
and no visualization dependencies. This is the seam a future web backend
would call through directly (construct a State/SimParams, call
core.simulate.simulate, serialize the returned Trajectory).

Dimensionality: positions/velocities are [N, D] with D=2 by default, but
nothing in this module (or integrators/forces/contacts) hardcodes D=2, so
the same code works for D=3 once rigid_body.py introduces 3D bodies.
"""

from dataclasses import dataclass, replace
from typing import Optional

import torch


@dataclass
class State:
    """Instantaneous simulation state for a set of N point particles.

    positions:  [N, D] tensor
    velocities: [N, D] tensor
    masses:     [N] tensor

    Optional rigid-body fields (populated only when simulating rigid bodies,
    see core.rigid_body). Left as None for pure particle sims so Phase 1-3
    code paths are unaffected.
    """

    positions: torch.Tensor
    velocities: torch.Tensor
    masses: torch.Tensor
    orientation: Optional[torch.Tensor] = None       # [4] quaternion (w,x,y,z)
    angular_velocity: Optional[torch.Tensor] = None   # [3]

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
    """Physical + numerical parameters for a simulation run.

    Every field is a tensor (0-d or small) so any of them can be marked
    requires_grad=True for system identification / inverse problems without
    changing simulate.py.
    """

    dt: torch.Tensor
    gravity: torch.Tensor          # [D]
    drag_coeff: torch.Tensor       # scalar
    ground_height: torch.Tensor    # scalar
    contact_stiffness: torch.Tensor    # scalar (spring constant k)
    contact_damping: torch.Tensor      # scalar (damper constant c)
    contact_smoothing: torch.Tensor    # scalar, controls sigmoid sharpness
    restitution: Optional[torch.Tensor] = None   # optional, used by some contact models
    integrator: str = "semi_implicit_euler"  # "semi_implicit_euler" | "velocity_verlet"
    springs: Optional[list] = None  # list of (i, j, rest_length, k) tuples
    inertia_tensor: Optional[torch.Tensor] = None  # [3,3], rigid body only
    checkpoint: bool = False  # use torch.utils.checkpoint for long rollouts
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
    """Convenience constructor building a SimParams with plain-float inputs."""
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
    """Result of a simulation rollout.

    positions: [T, N, D]
    velocities: [T, N, D]
    orientations: Optional [T, 4]  (rigid body only, single body)
    angular_velocities: Optional [T, 3]
    """

    positions: torch.Tensor
    velocities: torch.Tensor
    orientations: Optional[torch.Tensor] = None
    angular_velocities: Optional[torch.Tensor] = None
