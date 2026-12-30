# diffphys

A differentiable physics library in PyTorch for particles and a single 3D rigid body.
Run a trajectory forward, then use its gradients to aim a bouncing ball, estimate
drag from observed positions, or find the spin that brings a rod down flat.

## Setup

Run these commands from the project root. Use Python 3.10 or later with a
compatible PyTorch build. CPU execution is enough. The first command after
activation installs the CPU build on Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch>=2.0' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -m compileall -q diffphys
python -m pytest -q
```

There is no native build or separate installation step. For a quick check,
simulate one second of free fall with velocity Verlet.

```python
import torch

from diffphys.core.simulate import simulate
from diffphys.core.state import State, default_sim_params

state = State(
    positions=torch.tensor([[0., 10.]]),
    velocities=torch.tensor([[2., 0.]]),
    masses=torch.ones(1),
)
params = default_sim_params(dt=0.01, integrator="velocity_verlet")
traj = simulate(state, params, n_steps=100)
print(traj.positions[-1, 0].tolist())  #about [2.0, 5.095]
```

## Demos and benchmark

The demos create or replace PNGs and GIFs under `diffphys/demo/outputs/`.
Use the Agg backend for headless runs.

```bash
export MPLBACKEND=Agg
python -m diffphys.demo.run_particle_demo
python -m diffphys.demo.run_sysid_demo
python -m diffphys.demo.run_bounce_inverse_demo
python -m diffphys.demo.run_rigid_body_demo
```

The bounce demo compares Adam with random search using 250 forward simulations
each. It reports the first zero-based iteration below a mean squared position
error of 0.02. The plot counts evaluations starting at one. Random search
reports its best result so far. Adam reports the current result. This compares
simulation counts. Backpropagation adds work to each Adam step.

### Measured results

One CPU run on an AMD Ryzen 5 5600H with Python 3.10.12 and PyTorch 2.14.0+cpu
gave the following results. The inverse demos use seed 0, and random search
uses a separate generator with seed 1.

| Example | Run | Result |
| --- | --- | --- |
| Particle | 400 steps of 0.01 s | Final position (9.8904, −0.0052) |
| Drag fit | 200 observed steps, 300 iterations | 0.0200 initial guess, 0.3500 recovered, 0.3500 true |
| Bounce control | 300 steps per evaluation, target (7, 0) | Adam reached threshold at 7 and finished at 0.000014 MSE. Random search reached it at 80 and finished at 0.000017. |
| Rod | 400-step toss, 130-step fit, 150 iterations | Initial y spin 0.9034 rad/s, final quaternion MSE 0.000084 |

The 17 tests include projectile range (0.0147% relative error), spring return
after one period (0.0051% error relative to the stretch), angular momentum
magnitude (0.1530% maximum relative drift), vertical gradients through one
and three impacts, and drag recovery from 50 noisy samples with seed 7.

See the [simulation and solver guide](diffphys/README.md) for conventions,
limits and individual validation commands. A web backend remains a possible
future consumer of the tensor API.
