"""Loss functions for inverse problems: control and system identification.

Pure functions of tensors in, scalar tensor out -- no dependency on the
solver or simulator internals beyond the Trajectory container shape.
"""

import torch

from diffphys.core.state import Trajectory


def target_position_loss(trajectory: Trajectory, target: torch.Tensor, weight_final: float = 1.0,
                          particle_index: int = 0, timestep: int = -1) -> torch.Tensor:
    """MSE between a particle's position at `timestep` (default: final) and
    a target position. Used for control problems ("land on this target").
    """
    pos = trajectory.positions[timestep, particle_index]
    return weight_final * torch.mean((pos - target) ** 2)


def trajectory_matching_loss(trajectory: Trajectory, observed_trajectory: torch.Tensor) -> torch.Tensor:
    """MSE between an entire simulated position rollout and an observed one.
    Used for system identification ("what parameter explains this data").

    trajectory.positions and observed_trajectory must have the same shape
    [T, N, D] (or be broadcastable).
    """
    return torch.mean((trajectory.positions - observed_trajectory) ** 2)
