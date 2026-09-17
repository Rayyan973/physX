"""Phase 1 demo: forward particle simulation with gravity, drag, a spring,
and soft ground contact -- visualized as static plots + a rollout animation.
"""

import os

import torch

from diffphys.core.state import State, default_sim_params
from diffphys.core.simulate import simulate
from diffphys.viz.plot_trajectory import plot_trajectory_2d, plot_position_vs_time
from diffphys.viz.animate import animate_rollout

OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Bouncing, drag-damped projectile
    state = State(
        positions=torch.tensor([[0.0, 4.0]]),
        velocities=torch.tensor([[3.0, 2.0]]),
        masses=torch.tensor([1.0]),
    )
    params = default_sim_params(
        dt=0.01, gravity=(0.0, -9.81), drag_coeff=0.1, ground_height=0.0,
        contact_stiffness=3000.0, contact_damping=50.0, contact_smoothing=100.0,
        integrator="velocity_verlet",
    )
    n_steps = 400
    traj = simulate(state, params, n_steps)

    ax = plot_trajectory_2d(traj.positions, title="Bouncing particle with drag")
    ax.figure.savefig(os.path.join(OUT_DIR, "particle_trajectory.png"), dpi=120)

    ax2 = plot_position_vs_time(traj.positions, dt=0.01)
    ax2.figure.savefig(os.path.join(OUT_DIR, "particle_position_vs_time.png"), dpi=120)

    anim = animate_rollout(traj.positions, interval_ms=15)
    anim.save(os.path.join(OUT_DIR, "particle_rollout.gif"), writer="pillow", fps=30)

    print(f"Simulated {n_steps} steps. Final position: {traj.positions[-1, 0].tolist()}")
    print(f"Saved plots and animation to {OUT_DIR}")


if __name__ == "__main__":
    main()
