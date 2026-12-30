"""Phase 4 demo: rigid rod tossed into the air, landing on the ground, then
an inverse solve for the initial angular velocity that makes it land flat
(final orientation = identity quaternion), by backpropagating through the
full rigid-body simulation including contact.
"""

import os

import torch

from diffphys.core.state import State, default_sim_params
from diffphys.core.simulate import simulate_rigid_body
from diffphys.core.rigid_body import rod_inertia_tensor, identity_quaternion
from diffphys.viz.plot_trajectory import plot_loss_curve

OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")


def make_params():
    inertia = rod_inertia_tensor(mass=1.0, length=1.0)
    params = default_sim_params(
        dt=0.005, gravity=(0.0, 0.0, -9.81), ground_height=0.0,
        contact_stiffness=2500.0, contact_damping=45.0, contact_smoothing=90.0,
    )
    params.inertia_tensor = inertia
    return params


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(0)

    length = 1.0
    contact_points = torch.tensor([[length / 2, 0.0, 0.0], [-length / 2, 0.0, 0.0]])
    params = make_params()
    n_steps = 400

    # --- Forward demo: toss the rod with linear + angular velocity ---
    forward_state = State(
        positions=torch.tensor([[0.0, 0.0, 3.0]]),
        velocities=torch.tensor([[1.0, 0.0, 0.5]]),
        masses=torch.tensor([1.0]),
        orientation=identity_quaternion(),
        angular_velocity=torch.tensor([0.0, 3.0, 0.0]),
    )
    with torch.no_grad():
        forward_traj = simulate_rigid_body(forward_state, params, n_steps, contact_points)
    assert forward_traj.orientations is not None
    print(f"Forward toss: final orientation = {forward_traj.orientations[-1].tolist()}")
    print(f"Forward toss: final position    = {forward_traj.positions[-1, 0].tolist()}")

    # --- Inverse solve: find initial angular velocity so the rod lands flat ---
    target_orientation = identity_quaternion()
    n_steps_inverse = 130  # window that includes contact but not full settling (see validation notes)

    omega_guess = torch.tensor([0.0, 4.0, 0.0], requires_grad=True)
    optimizer = torch.optim.Adam([omega_guess], lr=0.1)

    losses = []
    n_iters = 150
    for i in range(n_iters):
        optimizer.zero_grad()
        state = State(
            positions=torch.tensor([[0.0, 0.0, 2.0]]),
            velocities=torch.tensor([[0.0, 0.0, 0.0]]),
            masses=torch.tensor([1.0]),
            orientation=identity_quaternion(),
            angular_velocity=omega_guess,
        )
        traj = simulate_rigid_body(state, params, n_steps_inverse, contact_points)
        assert traj.orientations is not None
        final_q = traj.orientations[-1]
        loss = torch.mean((final_q - target_orientation) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([omega_guess], 5.0)
        losses.append(loss.item())
        if i+1 < n_iters:
            optimizer.step()

    print(f"Recovered angular velocity: {omega_guess.detach().tolist()}")
    print(f"Final orientation loss:     {losses[-1]:.6f}")
    assert losses[-1] < 0.01, "Rigid body inverse solve did not converge"

    ax = plot_loss_curve(losses, label="orientation MSE loss")
    ax.set_title("Rigid body inverse solve: converge to flat landing")
    ax.figure.savefig(os.path.join(OUT_DIR, "rigid_body_inverse_loss.png"), dpi=120)
    print(f"Saved plot to {OUT_DIR}")


if __name__ == "__main__":
    main()
