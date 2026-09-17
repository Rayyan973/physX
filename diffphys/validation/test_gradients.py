"""Phase 2 validation: finite-difference gradient checks through the
simulator, including through ground bounces.

If these fail (zero/NaN/wildly-off gradients), the usual culprit is a hard
branch hiding in core/contacts.py -- widen params.contact_smoothing's
effective smoothing region (lower the smoothing constant) and re-run.

Run directly: python -m diffphys.validation.test_gradients
"""

import torch

from diffphys.core.state import State, default_sim_params
from diffphys.core.simulate import simulate


def _final_x_position(vx0: float, vy0: float, n_steps: int, params) -> torch.Tensor:
    v0 = torch.tensor([vx0, vy0], requires_grad=True)
    state = State(
        positions=torch.tensor([[0.0, 5.0]]),
        velocities=v0.unsqueeze(0),
        masses=torch.tensor([1.0]),
    )
    traj = simulate(state, params, n_steps)
    return traj.positions[-1, 0, 0], v0


def _check_gradient(name: str, vx0: float, vy0: float, n_steps: int, params, eps=1e-3, tol=0.03):
    # autograd gradient
    final_x, v0 = _final_x_position(vx0, vy0, n_steps, params)
    final_x.backward()
    grad_autograd = v0.grad[0].item()

    # finite difference w.r.t. vx0 (holding vy0 fixed)
    with torch.no_grad():
        fx_plus, _ = _final_x_position(vx0 + eps, vy0, n_steps, params)
        fx_minus, _ = _final_x_position(vx0 - eps, vy0, n_steps, params)
    grad_fd = (fx_plus.item() - fx_minus.item()) / (2 * eps)

    denom = max(abs(grad_fd), 1e-6)
    rel_error = abs(grad_autograd - grad_fd) / denom

    assert not torch.isnan(torch.tensor(grad_autograd)), f"{name}: autograd gradient is NaN"
    assert abs(grad_autograd) > 1e-8, f"{name}: autograd gradient is ~zero ({grad_autograd})"
    assert rel_error < tol, (
        f"{name}: gradient mismatch: autograd={grad_autograd:.6f} fd={grad_fd:.6f} "
        f"rel_error={rel_error:.4%}"
    )
    print(f"[OK] {name}: autograd={grad_autograd:.6f} fd={grad_fd:.6f} rel_error={rel_error:.4%}")


def test_no_bounce_gradient():
    params = default_sim_params(dt=0.01, gravity=(0.0, -9.81), ground_height=-1e6)
    _check_gradient("no-bounce", vx0=3.0, vy0=5.0, n_steps=50, params=params)


def test_single_bounce_gradient():
    params = default_sim_params(dt=0.01, gravity=(0.0, -9.81), ground_height=0.0,
                                 contact_stiffness=3000.0, contact_damping=50.0,
                                 contact_smoothing=100.0)
    _check_gradient("single-bounce", vx0=3.0, vy0=2.0, n_steps=120, params=params)


def test_multi_bounce_gradient():
    params = default_sim_params(dt=0.005, gravity=(0.0, -9.81), ground_height=0.0,
                                 contact_stiffness=2000.0, contact_damping=30.0,
                                 contact_smoothing=80.0, drag_coeff=0.05)
    _check_gradient("multi-bounce", vx0=2.0, vy0=6.0, n_steps=400, params=params, tol=0.05)


if __name__ == "__main__":
    test_no_bounce_gradient()
    test_single_bounce_gradient()
    test_multi_bounce_gradient()
    print("All Phase 2 gradient validation tests passed.")
