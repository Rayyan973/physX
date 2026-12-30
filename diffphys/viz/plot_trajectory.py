"""Static matplotlib plots of trajectories.

Takes plain tensors/arrays as input -- no dependency on solver or simulator
internals -- so a future web frontend can request the same underlying data
as JSON and swap the renderer without touching this logic.
"""

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def plot_trajectory_2d(positions, particle_index: int = 0, target=None, ground_height: float = 0.0,
                        title: str = "Trajectory", ax=None, show: bool = False):
    """Plot the 2D path (x vs y) of one particle across a [T, N, 2] positions
    array/tensor.
    """
    positions = _to_numpy(positions)
    xs = positions[:, particle_index, 0]
    ys = positions[:, particle_index, 1]

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(xs, ys, color="#3b82f6", linewidth=2, label="trajectory")
    ax.axhline(ground_height, color="#6b7280", linestyle="--", linewidth=1, label="ground")
    ax.scatter([xs[0]], [ys[0]], color="#22c55e", zorder=5, label="start")
    ax.scatter([xs[-1]], [ys[-1]], color="#ef4444", zorder=5, label="end")
    if target is not None:
        target = _to_numpy(target)
        ax.scatter([target[0]], [target[1]], marker="x", color="#f59e0b", s=100, zorder=5, label="target")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")

    if show:
        plt.show()
    return ax


def plot_position_vs_time(positions, dt: float, particle_index: int = 0, ax=None, show: bool = False):
    """Plot x(t) and y(t) over time for one particle."""
    positions = _to_numpy(positions)
    t = np.arange(1, positions.shape[0]+1) * dt
    xs = positions[:, particle_index, 0]
    ys = positions[:, particle_index, 1]

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(t, xs, label="x(t)", color="#3b82f6")
    ax.plot(t, ys, label="y(t)", color="#ef4444")
    ax.set_xlabel("time")
    ax.set_ylabel("position")
    ax.legend()
    if show:
        plt.show()
    return ax


def plot_loss_curve(losses, label: str = "loss", ax=None, show: bool = False, log_scale: bool = True):
    losses = _to_numpy(losses)
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(losses, label=label)
    if log_scale:
        ax.set_yscale("log")
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss")
    ax.legend()
    if show:
        plt.show()
    return ax


def plot_control_comparison(losses, baseline):
    fig, ax = plt.subplots(figsize=(6, 4))
    steps = np.arange(1, len(losses)+1)
    ax.plot(steps, losses, label="gradient descent")
    ax.plot(steps, baseline, label="random search")
    ax.set_yscale("log")
    ax.set_xlabel("simulator evaluations")
    ax.set_ylabel("mean squared position error")
    ax.legend()
    ax.set_title("Gradient descent vs. random search")
    return fig


def plot_drag_fit(estimates, true_drag, losses):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(estimates, color="#3b82f6", label="estimate")
    axes[0].axhline(true_drag, color="#ef4444", linestyle="--", label="true value")
    axes[0].set_xlabel("iteration")
    axes[0].set_ylabel("drag coefficient")
    axes[0].legend()
    axes[0].set_title("Parameter convergence")

    plot_loss_curve(losses, label="trajectory matching loss", ax=axes[1])
    axes[1].set_title("Loss curve")

    fig.tight_layout()
    return fig
