"""Phase 3 demo: system identification via gradient descent.

Generates a synthetic "observed" trajectory using a known ground-truth drag
coefficient, then recovers that coefficient starting from a deliberately
wrong initial guess, purely by minimizing trajectory-matching loss through
the differentiable simulator.
"""

import os

import torch

from diffphys.core.state import State, default_sim_params
from diffphys.core.simulate import simulate
from diffphys.inverse.solvers import solve_system_id
from diffphys.viz.plot_trajectory import plot_loss_curve

OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(0)

    n_steps = 200
    true_drag = 0.35
    wrong_guess = 0.02

    initial_state = State(
        positions=torch.tensor([[0.0, 4.0]]),
        velocities=torch.tensor([[3.0, 4.0]]),
        masses=torch.tensor([1.0]),
    )

    true_params = default_sim_params(
        dt=0.01, gravity=(0.0, -9.81), ground_height=0.0,
        contact_stiffness=3000.0, contact_damping=50.0, contact_smoothing=100.0,
        drag_coeff=true_drag,
    )
    with torch.no_grad():
        observed_traj = simulate(initial_state, true_params, n_steps)
    observed_positions = observed_traj.positions.detach()

    base_params = default_sim_params(
        dt=0.01, gravity=(0.0, -9.81), ground_height=0.0,
        contact_stiffness=3000.0, contact_damping=50.0, contact_smoothing=100.0,
        drag_coeff=0.0,  # placeholder, replaced by solver each iter
    )

    history = solve_system_id(
        observed_positions, initial_state, base_params,
        unknown_param_name="drag_coeff", n_steps=n_steps,
        init_guess=wrong_guess, lr=0.02, n_iters=300, clip_grad_norm=5.0,
    )

    recovered = history.param_estimates[-1]
    rel_error = abs(recovered - true_drag) / true_drag
    print(f"True drag coefficient:      {true_drag:.4f}")
    print(f"Wrong initial guess:        {wrong_guess:.4f}")
    print(f"Recovered drag coefficient: {recovered:.4f}")
    print(f"Relative error:             {rel_error:.2%}")

    assert rel_error < 0.05, f"System ID did not recover drag coefficient (rel_error={rel_error:.2%})"

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.param_estimates, color="#3b82f6", label="estimate")
    axes[0].axhline(true_drag, color="#ef4444", linestyle="--", label="true value")
    axes[0].set_xlabel("iteration")
    axes[0].set_ylabel("drag coefficient")
    axes[0].legend()
    axes[0].set_title("Parameter convergence")

    plot_loss_curve(history.losses, label="trajectory matching loss", ax=axes[1])
    axes[1].set_title("Loss curve")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "sysid_convergence.png"), dpi=120)
    print(f"Saved plot to {OUT_DIR}")


if __name__ == "__main__":
    main()
