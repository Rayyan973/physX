"""Rigid body orientation (quaternion) math and Euler's rotation equation.

Orientation is represented as a quaternion [w, x, y, z] (Hamilton
convention) rather than Euler angles, to avoid gimbal lock and keep the
integration fully differentiable. All functions are pure tensor ops with no
Python-level branching on tensor values.

A single rigid body's extra state (beyond core.state.State's positions /
velocities / masses) is:
    orientation:       [4]  quaternion, body-frame -> world-frame rotation
    angular_velocity:  [3]  BODY-frame angular velocity
    inertia_tensor:    [3,3] constant, in the body frame (diagonal for a
                        rod/box aligned with its principal axes)
"""

import torch


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / (torch.linalg.norm(q) + 1e-12)


def quat_mult(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product q1 * q2, both [4] = [w, x, y, z]."""
    w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
    w2, x2, y2, z2 = q2[0], q2[1], q2[2], q2[3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return torch.stack([w, x, y, z])


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Quaternion [w,x,y,z] -> 3x3 rotation matrix (body -> world)."""
    q = quat_normalize(q)
    w, x, y, z = q[0], q[1], q[2], q[3]
    R = torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)]),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)]),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]),
    ])
    return R


def identity_quaternion(dtype=torch.float32, device=None) -> torch.Tensor:
    return torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=dtype, device=device)


def integrate_quaternion(q: torch.Tensor, omega_body: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    """Advance orientation by one step given BODY-frame angular velocity.

    q_dot = 0.5 * q (x) [0, omega_body]   (Hamilton product)
    Explicit-Euler update followed by renormalization (keeps ||q||=1, and
    stays fully differentiable -- no branching).
    """
    omega_quat = torch.cat([torch.zeros(1, dtype=q.dtype, device=q.device), omega_body])
    q_dot = 0.5 * quat_mult(q, omega_quat)
    q_new = q + q_dot * dt
    return quat_normalize(q_new)


def euler_angular_acceleration(
    omega_body: torch.Tensor, inertia_tensor: torch.Tensor, torque_body: torch.Tensor
) -> torch.Tensor:
    """Euler's rotation equation (body frame, principal-axis form not assumed):

        I * omega_dot = torque_body - omega_body x (I * omega_body)
        omega_dot = I^-1 (torque_body - omega_body x (I * omega_body))
    """
    I_omega = inertia_tensor @ omega_body
    gyroscopic = torch.linalg.cross(omega_body, I_omega)
    I_inv = torch.linalg.inv(inertia_tensor)
    return I_inv @ (torque_body - gyroscopic)


def angular_momentum_world(
    omega_body: torch.Tensor, inertia_tensor: torch.Tensor, q: torch.Tensor
) -> torch.Tensor:
    """World-frame angular momentum L = R (I omega_body), used for the
    conservation-of-angular-momentum sanity check.
    """
    R = quat_to_rotmat(q)
    L_body = inertia_tensor @ omega_body
    return R @ L_body


def rod_inertia_tensor(mass: float, length: float, thin_axis_eps: float = 0.01,
                        dtype=torch.float32) -> torch.Tensor:
    """Inertia tensor (body frame, principal axes) for a uniform thin rod of
    given mass and length, aligned with the local x-axis.

    I_yy = I_zz = m*L^2/12 (standard thin-rod formula).
    I_xx (about the rod's own long axis) is formally ~0 for an idealized
    1-D rod; we keep a small nonzero value (thin_axis_eps fraction of I_yy)
    so the inertia tensor stays invertible in Euler's equation.
    """
    I_yy = mass * length * length / 12.0
    I_xx = thin_axis_eps * I_yy
    return torch.diag(torch.tensor([I_xx, I_yy, I_yy], dtype=dtype))


def box_inertia_tensor(mass: float, extents, dtype=torch.float32) -> torch.Tensor:
    """Inertia tensor (body frame) for a uniform solid box with full side
    lengths `extents` = (lx, ly, lz).
    """
    lx, ly, lz = extents
    I_xx = mass * (ly * ly + lz * lz) / 12.0
    I_yy = mass * (lx * lx + lz * lz) / 12.0
    I_zz = mass * (lx * lx + ly * ly) / 12.0
    return torch.diag(torch.tensor([I_xx, I_yy, I_zz], dtype=dtype))
