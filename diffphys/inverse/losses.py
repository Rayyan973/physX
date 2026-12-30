import torch

from diffphys.core.state import Trajectory

def target_position_loss(
    trajectory: Trajectory, target: torch.Tensor, weight_final: float = 1.0,
    particle_index: int = 0, timestep: int = -1
) -> torch.Tensor:
    #match one particle at one step
    pos = trajectory.positions[timestep, particle_index]
    error = pos - target
    return weight_final * torch.mean(error**2)

def trajectory_matching_loss(
    trajectory: Trajectory, observed_trajectory: torch.Tensor
) -> torch.Tensor:
    #compare all positions, shape [T, N, D] or broadcastable
    error = trajectory.positions - observed_trajectory
    return torch.mean(error**2)
