"""Gradient-descent inverse solvers: control (find initial conditions) and
system identification (find a hidden physical parameter), both by
backpropagating through the full differentiable simulator.
"""

from dataclasses import replace
from typing import List, Optional

import torch

from diffphys.core.state import State, SimParams, Trajectory
from diffphys.core.simulate import simulate
from diffphys.inverse.losses import target_position_loss, trajectory_matching_loss


def clip_grad_norm_(tensor: torch.Tensor, max_norm: float) -> torch.Tensor:
    """torch.nn.utils.clip_grad_norm_-style clipping for a single raw tensor's
    .grad, since we're optimizing free tensors (initial velocity, a scalar
    physical parameter) rather than nn.Module parameters. In-place on
    tensor.grad; returns the pre-clip norm.
    """
    if max_norm < 0:
        raise ValueError("max_norm must be nonnegative")
    if tensor.grad is None:
        return tensor.new_zeros(())
    total_norm = tensor.grad.norm()
    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1:
        tensor.grad.mul_(clip_coef)
    return total_norm


class ControlOptimizationHistory:
    def __init__(self):
        self.losses: List[float] = []
        self.velocities: List[torch.Tensor] = []
        self.trajectories: List[torch.Tensor] = []  # detached positions [T,N,D] per iter


def solve_control(
    initial_state: State,
    params: SimParams,
    target: torch.Tensor,
    n_steps: int,
    lr: float = 0.1,
    n_iters: int = 200,
    init_velocity: Optional[torch.Tensor] = None,
    particle_index: int = 0,
    clip_grad_norm: Optional[float] = None,
) -> ControlOptimizationHistory:
    """Optimize the initial velocity of `initial_state` so that the
    particle at `particle_index` ends up at `target` after n_steps, by
    backpropagating target_position_loss through the simulator.

    Returns the full optimization history (loss + trajectory per iteration)
    so it can be animated later via viz.animate.animate_optimization.
    """
    if n_iters <= 0:
        raise ValueError("n_iters must be positive")
    if not torch.isfinite(target).all():
        raise ValueError("target must be finite")
    if init_velocity is None:
        velocity = initial_state.velocities.clone().detach()
    else:
        velocity = init_velocity.clone().detach()
    velocity.requires_grad_(True)

    optimizer = torch.optim.Adam([velocity], lr=lr)
    history = ControlOptimizationHistory()

    for _ in range(n_iters):
        optimizer.zero_grad()
        state = replace(initial_state, velocities=velocity)
        traj = simulate(state, params, n_steps)
        loss = target_position_loss(traj, target, particle_index=particle_index)
        velocity.grad = torch.autograd.grad(loss, velocity)[0]
        if not torch.isfinite(loss) or not torch.isfinite(velocity.grad).all():
            raise FloatingPointError("non-finite control loss or gradient")
        if clip_grad_norm is not None:
            clip_grad_norm_(velocity, clip_grad_norm)

        history.losses.append(loss.item())
        history.velocities.append(velocity.detach().clone())
        history.trajectories.append(traj.positions.detach())
        optimizer.step()

    return history


class SysIdOptimizationHistory:
    def __init__(self):
        self.losses: List[float] = []
        self.param_estimates: List[float] = []


def solve_system_id(
    observed_trajectory: torch.Tensor,
    initial_state: State,
    params: SimParams,
    unknown_param_name: str,
    n_steps: int,
    init_guess: float,
    lr: float = 0.05,
    n_iters: int = 200,
    clip_grad_norm: Optional[float] = None,
) -> SysIdOptimizationHistory:
    """Recover a single scalar physical parameter (e.g. drag_coeff,
    restitution-like contact_stiffness) by minimizing trajectory_matching_loss
    against `observed_trajectory`, treating that one parameter as the only
    requires_grad=True variable.
    """
    if unknown_param_name not in ("dt", "drag_coeff", "ground_height", "contact_stiffness",
                                  "contact_damping", "contact_smoothing"):
        raise ValueError("expected a scalar simulation parameter")
    if n_iters <= 0:
        raise ValueError("n_iters must be positive")
    if observed_trajectory.shape != (n_steps, *initial_state.positions.shape):
        raise ValueError("observations must have shape [n_steps, N, D]")
    if not torch.isfinite(observed_trajectory).all():
        raise ValueError("observations must be finite")

    estimate = params.dt.new_tensor(float(init_guess), requires_grad=True)
    step_params = replace(params)
    setattr(step_params, unknown_param_name, estimate)
    optimizer = torch.optim.Adam([estimate], lr=lr)
    history = SysIdOptimizationHistory()

    for _ in range(n_iters):
        optimizer.zero_grad()
        traj = simulate(initial_state, step_params, n_steps)
        loss = trajectory_matching_loss(traj, observed_trajectory)
        estimate.grad = torch.autograd.grad(loss, estimate)[0]
        if not torch.isfinite(loss) or not torch.isfinite(estimate.grad):
            raise FloatingPointError("non-finite fit loss or gradient")
        if clip_grad_norm is not None:
            clip_grad_norm_(estimate, clip_grad_norm)
        history.losses.append(loss.item())
        history.param_estimates.append(estimate.item())
        optimizer.step()

    return history
