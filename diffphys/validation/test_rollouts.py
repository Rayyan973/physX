import math
from dataclasses import replace

import pytest
import torch

from diffphys.core.simulate import simulate, simulate_rigid_body
from diffphys.core.state import State, default_sim_params


def particle():
    return State(torch.tensor([[0., 5.]], dtype=torch.float64),
                 torch.tensor([[3., 2.]], dtype=torch.float64),
                 torch.ones(1, dtype=torch.float64))


def test_verlet_drag():
    state = particle()
    errors = []
    for steps in (10, 20):
        params = default_sim_params(dt=1/steps, gravity=(0., 0.), drag_coeff=1.,
                                    integrator="velocity_verlet", dtype=torch.float64)
        traj = simulate(state, params, steps)
        vx = traj.velocities[-1, 0, 0].item()
        errors.append(abs(vx - 3*math.exp(-1)))

    #halving dt should cut the error by about four
    assert errors[1] < 0.3*errors[0]
    assert errors[1] < 0.001


def test_checkpoint_gradients():
    state = particle()
    drag = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    params = default_sim_params(drag_coeff=drag, dtype=torch.float64)
    direct = simulate(state, params, 137)
    saved = simulate(state, replace(params, checkpoint=True, checkpoint_segments=4), 137)

    torch.testing.assert_close(direct.positions, saved.positions, rtol=0, atol=0)
    torch.testing.assert_close(direct.velocities, saved.velocities, rtol=0, atol=0)
    grad = torch.autograd.grad(direct.positions[-1].sum(), drag)[0]
    saved_grad = torch.autograd.grad(saved.positions[-1].sum(), drag)[0]
    assert abs(grad.item()) > 1e-4
    torch.testing.assert_close(grad, saved_grad)


def test_bad_inputs():
    state = particle()
    params = default_sim_params(dtype=torch.float64)
    with pytest.raises(ValueError, match="n_steps"):
        simulate(state, params, 0)
    with pytest.raises(ValueError, match="checkpoint_segments"):
        simulate(state, replace(params, checkpoint=True, checkpoint_segments=0), 5)
    with pytest.raises(ValueError, match="masses"):
        simulate(replace(state, masses=torch.zeros(1)), params, 1)
    with pytest.raises(ValueError, match="velocities"):
        simulate(replace(state, velocities=torch.zeros(2)), params, 1)
    with pytest.raises(ValueError, match="gravity"):
        simulate(state, default_sim_params(gravity=(0.,)), 1)
    with pytest.raises(ValueError, match="spring endpoints"):
        simulate(state, replace(params, springs=[(0, 1, 1., 5.)]), 1)
    with pytest.raises(ValueError, match="rigid body"):
        simulate_rigid_body(state, params, 3, torch.zeros(2, 3))
    assert simulate(state, params, 1).positions.shape == (1, 1, 2)
