"""Phase 3 demo: control via gradient descent through a bouncing trajectory.

Starts from a random initial-velocity guess, simulates a trajectory that
includes at least one ground bounce, and optimizes the initial velocity via
gradient descent (backprop through the simulator) to hit a target position.
Also runs the random-search baseline with the same simulator-evaluation
budget and reports iterations-to-convergence for both, plus a comparison
plot (loss vs. simulator evaluations).
"""

import os

import torch

from diffphys.core.state import State, default_sim_params
from diffphys.inverse.solvers import solve_control
from diffphys.inverse.baselines import random_search_control
from diffphys.inverse.losses import target_position_loss
from diffphys.viz.plot_trajectory import plot_trajectory_2d, plot_loss_curve
from diffphys.viz.animate import animate_optimization

OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(0)

    n_steps = 300
    params = default_sim_params(
        dt=0.01, gravity=(0.0, -9.81), ground_height=0.0,
        contact_stiffness=3000.0, contact_damping=50.0, contact_smoothing=100.0,
        drag_coeff=0.02,
    )

    initial_state = State(
        positions=torch.tensor([[0.0, 3.0]]),
        velocities=torch.tensor([[0.0, 0.0]]),  # overwritten by solver
        masses=torch.tensor([1.0]),
    )
    # Note: with this contact stiffness/damping the particle settles to a
    # resting equilibrium just below y=0 well before n_steps, so the
    # reachable target set is effectively 1-D in y; target y=0 sits inside it.
    target = torch.tensor([7.0, 0.0])  # requires at least one bounce to reach

    random_guess = torch.tensor([[1.5, 0.5]]) + torch.randn(1, 2) * 0.3
    print(f"Random initial velocity guess: {random_guess.tolist()}")

    n_iters = 250
    history = solve_control(
        initial_state, params, target, n_steps,
        lr=0.3, n_iters=n_iters, init_velocity=random_guess, clip_grad_norm=10.0,
    )

    threshold = 0.02
    converged_iter_grad = next(
        (i for i, l in enumerate(history.losses) if l < threshold), None
    )
    print(f"[gradient] final loss={history.losses[-1]:.6f} "
          f"converged at iter={converged_iter_grad}")

    baseline_history = random_search_control(
        initial_state, params, target, n_steps,
        n_evals=n_iters, search_std=2.0, center=random_guess, seed=1,
    )
    converged_iter_rs = next(
        (i for i, l in enumerate(baseline_history.losses) if l < threshold), None
    )
    print(f"[random search] final loss={baseline_history.losses[-1]:.6f} "
          f"converged at iter={converged_iter_rs}")

    assert history.losses[-1] < threshold, "Control demo did not converge below threshold"

    # Final trajectory plot
    final_velocity = history.velocities[-1]
    final_state = State(positions=initial_state.positions, velocities=final_velocity,
                         masses=initial_state.masses)
    from diffphys.core.simulate import simulate
    final_traj = simulate(final_state, params, n_steps)
    ax = plot_trajectory_2d(final_traj.positions, target=target, title="Converged bounce trajectory")
    ax.figure.savefig(os.path.join(OUT_DIR, "bounce_inverse_trajectory.png"), dpi=120)

    # Loss comparison plot (gradient vs random search, same eval budget)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history.losses, label="gradient descent")
    ax.plot(baseline_history.losses, label="random search")
    ax.set_yscale("log")
    ax.set_xlabel("simulator evaluations")
    ax.set_ylabel("loss (distance^2 to target)")
    ax.legend()
    ax.set_title("Gradient descent vs. random search")
    fig.savefig(os.path.join(OUT_DIR, "bounce_inverse_comparison.png"), dpi=120)

    # Optimization convergence animation
    anim = animate_optimization(history.trajectories, target=target, stride=5)
    anim.save(os.path.join(OUT_DIR, "bounce_inverse_optimization.gif"), writer="pillow", fps=10)

    print(f"Saved plots and animation to {OUT_DIR}")


if __name__ == "__main__":
    main()
