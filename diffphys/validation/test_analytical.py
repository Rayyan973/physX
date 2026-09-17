"""Phase 1 validation: compare the simulator against closed-form solutions.

Run directly:  python -m diffphys.validation.test_analytical
Or via pytest: pytest diffphys/validation/test_analytical.py
"""

import math

import torch

from diffphys.core.state import State, default_sim_params
from diffphys.core.simulate import simulate


def test_projectile_range():
    """Pure projectile motion (gravity only): compare final x to the
    closed-form range equation R = v^2 sin(2*theta) / g.
    """
    g = 9.81
    v0 = 20.0
    theta = math.radians(35.0)
    dt = 1e-4

    vx0 = v0 * math.cos(theta)
    vy0 = v0 * math.sin(theta)

    t_flight = 2 * vy0 / g
    n_steps = int(round(t_flight / dt))

    state = State(
        positions=torch.tensor([[0.0, 0.0]]),
        velocities=torch.tensor([[vx0, vy0]]),
        masses=torch.tensor([1.0]),
    )
    params = default_sim_params(
        dt=dt,
        gravity=(0.0, -g),
        drag_coeff=0.0,
        ground_height=-1e6,  # push ground far away: no contact interference
        integrator="semi_implicit_euler",
    )

    traj = simulate(state, params, n_steps)
    final_x = traj.positions[-1, 0, 0].item()

    R_analytical = v0 * v0 * math.sin(2 * theta) / g

    rel_error = abs(final_x - R_analytical) / R_analytical
    assert rel_error < 0.01, (
        f"Projectile range mismatch: sim={final_x:.4f} analytical={R_analytical:.4f} "
        f"rel_error={rel_error:.4%}"
    )
    print(f"[OK] projectile range: sim={final_x:.4f} analytical={R_analytical:.4f} "
          f"rel_error={rel_error:.4%}")


def test_spring_shm_period():
    """Mass on a spring (no gravity): after simulating exactly one analytical
    period T = 2*pi*sqrt(m/k), the displaced mass should return close to its
    initial displacement (undamped SHM property).
    """
    m = 1.0
    k = 50.0
    rest_length = 1.0
    x0_offset = 0.5  # initial stretch beyond rest length
    dt = 1e-4

    T = 2 * math.pi * math.sqrt(m / k)
    n_steps = int(round(T / dt))

    # particle 0: anchor with very large mass, stays effectively fixed
    # particle 1: the oscillating mass, displaced along +x from rest length
    state = State(
        positions=torch.tensor([[0.0, 0.0], [rest_length + x0_offset, 0.0]]),
        velocities=torch.tensor([[0.0, 0.0], [0.0, 0.0]]),
        masses=torch.tensor([1e8, m]),
    )
    params = default_sim_params(
        dt=dt,
        gravity=(0.0, 0.0),
        drag_coeff=0.0,
        ground_height=-1e6,
        integrator="velocity_verlet",
        springs=[(0, 1, rest_length, k)],
    )

    traj = simulate(state, params, n_steps)
    final_x = traj.positions[-1, 1, 0].item()
    expected_x = rest_length + x0_offset

    rel_error = abs(final_x - expected_x) / x0_offset
    assert rel_error < 0.05, (
        f"SHM period mismatch: sim_x={final_x:.4f} expected_x={expected_x:.4f} "
        f"rel_error={rel_error:.4%}"
    )
    print(f"[OK] spring SHM period: sim_x={final_x:.4f} expected_x={expected_x:.4f} "
          f"rel_error={rel_error:.4%}")


if __name__ == "__main__":
    test_projectile_range()
    test_spring_shm_period()
    print("All Phase 1 analytical validation tests passed.")
