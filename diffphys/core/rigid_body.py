#Hamilton quaternions [w, x, y, z] rotate body coordinates into the world frame
#angular velocity and inertia are in body coordinates

import torch

def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / (torch.linalg.norm(q) + 1e-12)

def quat_mult(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    #Hamilton product
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return torch.stack([w, x, y, z])

def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat_normalize(q)

    R = torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)]),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)]),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]),
    ])
    return R

def identity_quaternion(dtype=torch.float32, device=None) -> torch.Tensor:
    return torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=dtype, device=device)

def integrate_quaternion(q: torch.Tensor, omega_body: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    #q_dot = 0.5 q times [0, omega], normalize after the Euler step
    omega_quat = torch.cat([torch.zeros(1, dtype=q.dtype, device=q.device), omega_body])
    q_dot = 0.5 * quat_mult(q, omega_quat)
    q_new = q + q_dot * dt
    return quat_normalize(q_new)

def euler_angular_acceleration(
    omega_body: torch.Tensor, inertia_tensor: torch.Tensor, torque_body: torch.Tensor
) -> torch.Tensor:
    #I * omega_dot = torque - omega x (I * omega)
    angular_momentum = inertia_tensor @ omega_body
    gyroscopic = torch.linalg.cross(omega_body, angular_momentum)
    I_inv = torch.linalg.inv(inertia_tensor)
    return I_inv @ (torque_body - gyroscopic)

def angular_momentum_world(
    omega_body: torch.Tensor, inertia_tensor: torch.Tensor, q: torch.Tensor
) -> torch.Tensor:
    R = quat_to_rotmat(q)
    L_body = inertia_tensor @ omega_body
    return R @ L_body

def rod_inertia_tensor(
    mass: float, length: float, thin_axis_eps: float = 0.01, dtype=torch.float32
) -> torch.Tensor:
    #a thin rod lies along x
    #keep Ixx slightly above zero so we can invert the matrix
    I_yy = mass * length * length / 12.0
    I_xx = thin_axis_eps * I_yy
    return torch.diag(torch.tensor([I_xx, I_yy, I_yy], dtype=dtype))

def box_inertia_tensor(mass: float, extents, dtype=torch.float32) -> torch.Tensor:
    #extents are the full side lengths
    lx, ly, lz = extents
    I_xx = mass * (ly * ly + lz * lz) / 12.0
    I_yy = mass * (lx * lx + lz * lz) / 12.0
    I_zz = mass * (lx * lx + ly * ly) / 12.0
    return torch.diag(torch.tensor([I_xx, I_yy, I_zz], dtype=dtype))
