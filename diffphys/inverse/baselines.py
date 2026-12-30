"""Non-gradient baseline for the control problem: random search.

Uses the SAME simulator-evaluation budget as the gradient method (n_iters
forward simulate() calls) so the two can be compared fairly on a
loss-vs-simulator-evaluations plot.
"""

from dataclasses import replace
from typing import List, Optional

import torch

from diffphys.core.state import State, SimParams
from diffphys.core.simulate import simulate
from diffphys.inverse.losses import target_position_loss


class RandomSearchHistory:
    def __init__(self):
        self.losses: List[float] = []          # best-so-far loss after each eval
        self.best_velocity: Optional[torch.Tensor] = None


def random_search_control(
    initial_state: State,
    params: SimParams,
    target: torch.Tensor,
    n_steps: int,
    n_evals: int,
    search_std: float = 3.0,
    center: Optional[torch.Tensor] = None,
    particle_index: int = 0,
    seed: int = 0,
) -> RandomSearchHistory:
    """Sample n_evals candidate initial velocities from a Gaussian around
    `center` (default: the initial_state's own velocity), evaluate the
    resulting trajectory's loss, and track the best-so-far loss at each
    evaluation -- directly comparable to a gradient method run for the same
    number of simulator evaluations (n_iters).
    """
    if n_evals <= 0:
        raise ValueError("n_evals must be positive")
    if not torch.isfinite(target).all():
        raise ValueError("target must be finite")
    if center is None:
        center = initial_state.velocities.clone().detach()

    generator = torch.Generator(device=center.device).manual_seed(seed)
    history = RandomSearchHistory()
    best_loss = float("inf")
    best_velocity = center.clone()

    with torch.no_grad():
        for _ in range(n_evals):
            noise = torch.randn(center.shape, generator=generator, dtype=center.dtype, device=center.device) * search_std
            candidate_velocity = center + noise
            state = replace(initial_state, velocities=candidate_velocity)
            traj = simulate(state, params, n_steps)
            loss = target_position_loss(traj, target, particle_index=particle_index).item()

            if loss < best_loss:
                best_loss = loss
                best_velocity = candidate_velocity.clone()

            history.losses.append(best_loss)

    history.best_velocity = best_velocity
    return history
