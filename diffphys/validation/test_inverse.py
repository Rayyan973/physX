from dataclasses import replace

import pytest
import torch

from diffphys.core.simulate import simulate
from diffphys.core.state import State, default_sim_params
from diffphys.inverse.baselines import random_search_control
from diffphys.inverse.solvers import solve_control, solve_system_id

def projectile():
    return State(
        positions=torch.tensor([[0., 4.]], dtype=torch.float64),
        velocities=torch.tensor([[3., 4.]], dtype=torch.float64),
        masses=torch.ones(1, dtype=torch.float64),
    )

def test_recover_drag():
    state = projectile()
    params = default_sim_params(dt=0.02, dtype=torch.float64)
    steps = 50
    drag = 0.35
    true_drag = torch.tensor(drag, dtype=torch.float64)
    observed = simulate(state, replace(params, drag_coeff=true_drag), steps)
    generator = torch.Generator().manual_seed(7)
    noise = torch.randn(observed.positions.shape, generator=generator, dtype=torch.float64)
    positions = observed.positions + 0.001*noise

    history = solve_system_id(positions, state, params, "drag_coeff", steps, 0.02,
                              lr=0.03, n_iters=100, clip_grad_norm=5.)
    assert abs(history.param_estimates[-1] - drag) < 0.005
    assert history.param_estimates[0] == 0.02

    #each estimate should reproduce its own loss
    for i in (0, 25, 99):
        estimate = torch.tensor(history.param_estimates[i], dtype=torch.float64)
        traj = simulate(state, replace(params, drag_coeff=estimate), steps)
        loss = ((traj.positions - positions)**2).mean()
        assert history.losses[i] == pytest.approx(loss.item(), abs=1e-12)

def test_replay_control():
    state = projectile()
    params = default_sim_params(dtype=torch.float64)
    target = torch.tensor([1., 4.])
    history = solve_control(state, params, target, 20, n_iters=8, clip_grad_norm=1.)

    assert history.losses[-1] < history.losses[0]
    assert len(history.velocities) == len(history.trajectories) == len(history.losses) == 8
    for i, velocity in enumerate(history.velocities):
        traj = simulate(replace(state, velocities=velocity), params, 20)
        torch.testing.assert_close(traj.positions, history.trajectories[i])
        loss = ((traj.positions[-1, 0] - target)**2).mean()
        assert history.losses[i] == pytest.approx(loss.item())

    baseline = random_search_control(state, params, target, 20, n_evals=8, seed=1)
    assert len(baseline.losses) == 8
    assert baseline.losses == sorted(baseline.losses, reverse=True)
    assert baseline.best_velocity is not None
    best = simulate(replace(state, velocities=baseline.best_velocity), params, 20)
    loss = ((best.positions[-1, 0] - target)**2).mean()
    assert baseline.losses[-1] == pytest.approx(loss.item())

def test_invalid_fit():
    state = projectile()
    params = default_sim_params(dtype=torch.float64)
    with pytest.raises(ValueError, match="parameter"):
        solve_system_id(state.positions, state, params, "gravity", 1, 0., n_iters=1)
    with pytest.raises(ValueError, match="shape"):
        solve_system_id(state.positions, state, params, "drag_coeff", 10, 0., n_iters=1)
    with pytest.raises(ValueError, match="finite"):
        solve_control(state, params, torch.tensor([float("nan"), 0.]), 10, n_iters=1)
