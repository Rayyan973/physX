#fit a launch velocity and compare it with random search

import os

import torch

from diffphys.core.state import State, default_sim_params
from diffphys.inverse.solvers import solve_control
from diffphys.inverse.baselines import random_search_control
from diffphys.viz.plot_trajectory import plot_trajectory_2d, plot_control_comparison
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
        velocities=torch.tensor([[0.0, 0.0]]), #overwritten by solver
        masses=torch.tensor([1.0]),
    )

    #by step 300 the ball has settled, so the remaining error mostly comes from x
    target = torch.tensor([7.0, 0.0])

    random_guess = torch.tensor([[1.5, 0.5]]) + torch.randn(1, 2) * 0.3
    print(f"Random initial velocity guess: {random_guess.tolist()}")

    n_iters = 250
    history = solve_control(
        initial_state, params, target, n_steps,
        lr=0.3, n_iters=n_iters, init_velocity=random_guess, clip_grad_norm=10.0,
    )

    threshold = 0.02
    converged_iter_grad = next(
        (i for i, loss in enumerate(history.losses) if loss < threshold), None
    )
    print(f"[gradient] final loss={history.losses[-1]:.6f} "
          f"converged at iter={converged_iter_grad}")

    baseline_history = random_search_control(
        initial_state, params, target, n_steps,
        n_evals=n_iters, search_std=2.0, center=random_guess, seed=1,
    )
    converged_iter_rs = next(
        (i for i, loss in enumerate(baseline_history.losses) if loss < threshold), None
    )
    print(f"[random search] final loss={baseline_history.losses[-1]:.6f} "
          f"converged at iter={converged_iter_rs}")

    assert history.losses[-1] < threshold, "Control demo did not converge below threshold"

    ax = plot_trajectory_2d(
        history.trajectories[-1], target=target, title="Converged bounce trajectory"
    )
    ax.figure.savefig(os.path.join(OUT_DIR, "bounce_inverse_trajectory.png"), dpi=120)

    fig = plot_control_comparison(history.losses, baseline_history.losses)
    fig.savefig(os.path.join(OUT_DIR, "bounce_inverse_comparison.png"), dpi=120)

    anim = animate_optimization(history.trajectories, target=target, stride=5)
    anim.save(os.path.join(OUT_DIR, "bounce_inverse_optimization.gif"), writer="pillow", fps=10)

    print(f"Saved plots and animation to {OUT_DIR}")


if __name__ == "__main__":
    main()
