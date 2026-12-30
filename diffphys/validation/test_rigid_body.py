"""Phase 4 validation: rigid body sanity checks + gradient check through
ground contact.

Run directly: python -m diffphys.validation.test_rigid_body
"""

import torch

from diffphys.core.state import State, default_sim_params
from diffphys.core.simulate import simulate_rigid_body
from diffphys.core.rigid_body import (
    rod_inertia_tensor, identity_quaternion, angular_momentum_world,
)


def _rod_state(angular_velocity, position=(0.0, 0.0, 5.0), linear_velocity=(0.0, 0.0, 0.0)):
    return State(
        positions=torch.tensor([list(position)]),
        velocities=torch.tensor([list(linear_velocity)]),
        masses=torch.tensor([1.0]),
        orientation=identity_quaternion(),
        angular_velocity=torch.tensor(angular_velocity),
    )


def _no_ground_params(dt=0.005):
    return default_sim_params(
        dt=dt, gravity=(0.0, 0.0, 0.0), ground_height=-1e6,
        contact_stiffness=0.0, contact_damping=0.0, contact_smoothing=50.0,
    )


def test_zero_torque_orientation_constant():
    """With zero torque and zero initial angular velocity, orientation must
    not drift (regression test)."""
    state = _rod_state(angular_velocity=[0.0, 0.0, 0.0])
    params = _no_ground_params()
    params.inertia_tensor = rod_inertia_tensor(mass=1.0, length=1.0)
    contact_points = torch.zeros(2, 3)  # irrelevant: no ground nearby

    traj = simulate_rigid_body(state, params, n_steps=200, contact_points_body=contact_points)
    q0 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    assert traj.orientations is not None
    max_drift = (traj.orientations - q0).abs().max().item()
    assert max_drift < 1e-5, f"Orientation drifted with zero torque: max_drift={max_drift}"
    print(f"[OK] zero-torque orientation constant: max_drift={max_drift:.2e}")


def test_angular_momentum_conservation():
    """Free rotation (no external torque): angular momentum norm must stay
    constant within numerical tolerance."""
    state = _rod_state(angular_velocity=[0.5, 1.2, -0.3])
    params = _no_ground_params()
    inertia = rod_inertia_tensor(mass=1.0, length=1.0)
    params.inertia_tensor = inertia
    contact_points = torch.zeros(2, 3)

    n_steps = 500
    position = state.positions[0]
    velocity = state.velocities[0]
    orientation = state.orientation
    omega_body = state.angular_velocity

    L_norms = []
    from diffphys.core.simulate import _rigid_body_step
    for _ in range(n_steps):
        position, velocity, orientation, omega_body = _rigid_body_step(
            position, velocity, orientation, omega_body, state.masses[0], inertia,
            contact_points, params,
        )
        L = angular_momentum_world(omega_body, inertia, orientation)
        L_norms.append(torch.linalg.norm(L).item())

    L0 = L_norms[0]
    max_rel_drift = max(abs(l - L0) / L0 for l in L_norms)
    assert max_rel_drift < 0.02, f"Angular momentum not conserved: max_rel_drift={max_rel_drift:.4%}"
    print(f"[OK] angular momentum conservation: max_rel_drift={max_rel_drift:.4%}")


def test_orientation_gradient_through_contact():
    """Finite-difference check: d(final orientation component)/d(initial
    angular velocity), through a rollout that includes ground contact."""
    length = 1.0
    inertia = rod_inertia_tensor(mass=1.0, length=length)
    contact_points = torch.tensor([[length / 2, 0.0, 0.0], [-length / 2, 0.0, 0.0]])
    params = default_sim_params(
        dt=0.005, gravity=(0.0, 0.0, -9.81), ground_height=0.0,
        contact_stiffness=2000.0, contact_damping=40.0, contact_smoothing=80.0,
    )
    params.inertia_tensor = inertia
    # Chosen so the rollout includes ground contact (impact happens ~step
    # 128 at this dt/initial height) but stops before the contact damping
    # fully settles the rod to its flat resting orientation -- at full
    # settling, final orientation converges to the same fixed point
    # regardless of initial angular velocity, which correctly drives the
    # gradient to ~0 (not a bug, just outside the sensitive window).
    n_steps = 130

    def final_orientation_component(wy0: float, component: int = 2):
        omega0 = torch.tensor([0.0, wy0, 0.0], requires_grad=True)
        state = State(
            positions=torch.tensor([[0.0, 0.0, 2.0]]),
            velocities=torch.tensor([[0.0, 0.0, 0.0]]),
            masses=torch.tensor([1.0]),
            orientation=identity_quaternion(),
            angular_velocity=omega0,
        )
        traj = simulate_rigid_body(state, params, n_steps, contact_points)
        assert traj.orientations is not None
        return traj.orientations[-1, component], omega0

    out, omega0 = final_orientation_component(2.0)
    out.backward()
    grad_autograd = omega0.grad[1].item()

    eps = 1e-3
    with torch.no_grad():
        out_plus, _ = final_orientation_component(2.0 + eps)
        out_minus, _ = final_orientation_component(2.0 - eps)
    grad_fd = (out_plus.item() - out_minus.item()) / (2 * eps)

    denom = max(abs(grad_fd), 1e-6)
    rel_error = abs(grad_autograd - grad_fd) / denom
    assert not torch.isnan(torch.tensor(grad_autograd)), "rigid body gradient is NaN"
    assert abs(grad_fd) > 1e-5
    assert rel_error < 0.1, (
        f"rigid body gradient mismatch: autograd={grad_autograd:.6f} fd={grad_fd:.6f} "
        f"rel_error={rel_error:.4%}"
    )
    print(f"[OK] rigid body gradient through contact: autograd={grad_autograd:.6f} "
          f"fd={grad_fd:.6f} rel_error={rel_error:.4%}")


if __name__ == "__main__":
    test_zero_torque_orientation_constant()
    test_angular_momentum_conservation()
    test_orientation_gradient_through_contact()
    print("All Phase 4 validation tests passed.")
