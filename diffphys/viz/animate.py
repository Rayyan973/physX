"""Animated matplotlib visualizations.

Both functions take plain tensors/arrays -- no dependency on the solver or
simulator internals -- so they're reusable and so a future web frontend
could request the same data as JSON without touching this logic, just
swapping the renderer.
"""

from typing import List, Optional

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import torch


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def animate_rollout(positions, particle_index: int = 0, ground_height: float = 0.0,
                     interval_ms: int = 20, trail: bool = True, save_path: Optional[str] = None):
    """Simple playback of a rollout: a marker moving along the trajectory,
    with an optional fading trail. `positions` is [T, N, D] (D=2 supported
    directly here).
    """
    positions = _to_numpy(positions)
    xs = positions[:, particle_index, 0]
    ys = positions[:, particle_index, 1]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    pad = 0.1 * max(np.ptp(xs), np.ptp(ys), 1e-6)
    ax.set_xlim(xs.min() - pad, xs.max() + pad)
    ax.set_ylim(min(ys.min(), ground_height) - pad, ys.max() + pad)
    ax.axhline(ground_height, color="#6b7280", linestyle="--", linewidth=1)

    (point,) = ax.plot([], [], "o", color="#ef4444", markersize=10)
    (trail_line,) = ax.plot([], [], "-", color="#3b82f6", alpha=0.5, linewidth=1.5)

    def init():
        point.set_data([], [])
        trail_line.set_data([], [])
        return point, trail_line

    def update(frame):
        point.set_data([xs[frame]], [ys[frame]])
        if trail:
            trail_line.set_data(xs[: frame + 1], ys[: frame + 1])
        return point, trail_line

    anim = animation.FuncAnimation(
        fig, update, frames=len(xs), init_func=init, interval=interval_ms, blit=True
    )

    if save_path is not None:
        anim.save(save_path, writer="pillow")

    return anim


def animate_optimization(
    trajectory_history: List,
    target=None,
    particle_index: int = 0,
    ground_height: float = 0.0,
    interval_ms: int = 80,
    stride: int = 1,
    save_path: Optional[str] = None,
):
    """The key optimization-convergence visual: show the candidate trajectory
    bending, frame by frame, toward the target as optimization iterations
    progress. `trajectory_history` is a list of [T, N, D] arrays/tensors, one
    per optimization iteration (e.g. ControlOptimizationHistory.trajectories).
    """
    if not trajectory_history or stride <= 0:
        raise ValueError("expected a nonempty history and positive stride")
    steps = list(range(0, len(trajectory_history), stride))
    last = len(trajectory_history)-1
    if steps[-1] != last:
        steps.append(last)
    frames = [_to_numpy(trajectory_history[i]) for i in steps]

    all_x = np.concatenate([f[:, particle_index, 0] for f in frames])
    all_y = np.concatenate([f[:, particle_index, 1] for f in frames])

    if target is not None:
        target = _to_numpy(target)
        all_x = np.append(all_x, target[0])
        all_y = np.append(all_y, target[1])

    fig, ax = plt.subplots(figsize=(6, 4.5))
    pad = 0.1 * max(np.ptp(all_x), np.ptp(all_y), 1e-6)
    ax.set_xlim(all_x.min() - pad, all_x.max() + pad)
    ax.set_ylim(min(all_y.min(), ground_height) - pad, all_y.max() + pad)
    ax.axhline(ground_height, color="#6b7280", linestyle="--", linewidth=1)

    if target is not None:
        ax.scatter([target[0]], [target[1]], marker="x", color="#f59e0b", s=120, zorder=5, label="target")
        ax.legend(loc="best")

    (line,) = ax.plot([], [], "-", color="#3b82f6", linewidth=2)
    title = ax.set_title("iteration 0")

    def update(i):
        pos = frames[i]
        line.set_data(pos[:, particle_index, 0], pos[:, particle_index, 1])
        title.set_text(f"iteration {steps[i]}")
        return line, title

    anim = animation.FuncAnimation(fig, update, frames=len(frames), interval=interval_ms, blit=False)

    if save_path is not None:
        anim.save(save_path, writer="pillow")

    return anim
