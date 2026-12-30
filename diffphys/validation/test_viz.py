import matplotlib
import torch
from PIL import Image, ImageSequence

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from diffphys.viz.animate import animate_optimization
from diffphys.viz.plot_trajectory import plot_position_vs_time


def test_sample_times():
    positions = torch.tensor([[[0., 1.]], [[1., 2.]]])
    ax = plot_position_vs_time(positions, dt=0.1)
    try:
        assert list(ax.lines[0].get_xdata()) == [0.1, 0.2]
    finally:
        plt.close(ax.figure)


def test_animation_includes_last_step(tmp_path):
    frames = [torch.tensor([[[0., 1.]], [[float(i), 2.]]]) for i in range(4)]
    path = tmp_path / "fit.gif"
    try:
        animate_optimization(frames, target=[6., 3.], stride=2, save_path=str(path))
        with Image.open(path) as gif:
            assert len(list(ImageSequence.Iterator(gif))) == 3
        ax = plt.gca()
        assert ax.get_title() == "iteration 3"
        assert ax.get_xlim()[1] > 6.
        assert ax.get_ylim()[1] > 3.
    finally:
        plt.close()
