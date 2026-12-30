# Double pendulum: how far ahead can chaos be predicted?

![Two double pendulums that start 0.001 rad apart and soon follow different paths](assets/double_pendulum.gif)

The double pendulum follows simple, deterministic equations, yet two almost identical
starts soon lead to completely different motions. This project asks: **for how long can
a machine learning model predict a chaotic system, compared with the limit that chaos
itself imposes?**

This first phase builds the physical base: simulation, dataset, chaos analysis and
documentation. It contains no machine learning yet.

## Physics in brief

- Two point masses hang from massless rigid rods, without friction. The equations of
  motion are implemented in two equivalent forms, Euler-Lagrange and Hamilton.
- Energy is conserved, which gives a check of the numerical integration.
- Small errors grow on average as $e^{\lambda t}$, where $\lambda$ is the largest
  Lyapunov exponent. The prediction horizon is
  $t \approx (1/\lambda) \ln(\delta_{\max} / \delta_0)$.

![Regular and chaotic trajectories in state space](docs/figures/state_space.png)

The full derivation, with diagrams, is in [docs/physics.md](docs/physics.md).

With the default configuration:

| Quantity | Value |
| --- | --- |
| Largest Lyapunov exponent | 1.46 ± 0.02 1/s |
| Lyapunov time | 0.68 s |
| Prediction horizon, error from 1e-8 to 0.1 | 11.0 s |
| Largest energy drift in the dataset (20 s) | 1.7e-8 J |

The exponent belongs to one reference trajectory. Other initial conditions give other
values, and some are not chaotic.

## Installation

It requires [uv](https://docs.astral.sh/uv/), which also installs Python 3.12 if needed.
From the project folder:

```bash
uv sync
```

## Usage

All parameters, with their units, are in [config.toml](config.toml).

```bash
uv run generate-dataset    # writes data/trajectories.parquet
uv run create-figures      # writes docs/figures/*.png
uv run create-animation    # writes assets/double_pendulum.gif
uv run estimate-lyapunov   # prints the exponent, Lyapunov time and horizon
```

The dataset has one row per sample:

| Column | Meaning | Unit |
| --- | --- | --- |
| `trajectory_id` | Trajectory identifier | - |
| `time` | Time since the start | s |
| `theta1`, `theta2` | Angles from the downward vertical, not wrapped | rad |
| `omega1`, `omega2` | Angular velocities | rad/s |
| `p1`, `p2` | Canonical momenta | kg m²/s |
| `energy` | Total energy, zero potential at the pivot | J |

The data are not in the repository. The same seed, configuration and locked dependencies
reproduce them, although chaos can amplify rounding differences between platforms. For
the same reason, the last seconds of the most chaotic trajectories are not exact
solutions for their initial condition
([details](docs/physics.md#consequence-for-the-simulated-data)).

## Development

```bash
uv run pre-commit install
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## Structure

```text
config.toml               all parameters
docs/physics.md           full derivation, with its figures in docs/figures/
assets/                   animation
src/double_pendulum/
  config.py               configuration loading
  physics.py              equations of motion, momenta and energy
  simulation.py           numerical integration
  lyapunov.py             Lyapunov exponent and prediction horizon
  dataset.py              dataset generation
  animation.py            GIF creation
  figures.py              figures of the documentation
tests/                    physical checks
```

## Next steps

- [ ] Pending: train machine learning models to predict the trajectories.
- [ ] Pending: compare their prediction horizons, measured in Lyapunov times.

## References

Physics and methods:

- T. Shinbrot, C. Grebogi, J. Wisdom and J. A. Yorke, "Chaos in a double pendulum",
  *American Journal of Physics* 60(6), 491-499 (1992).
  [doi:10.1119/1.16860](https://doi.org/10.1119/1.16860)
- G. Benettin, L. Galgani and J.-M. Strelcyn, "Kolmogorov entropy and numerical
  experiments", *Physical Review A* 14(6), 2338-2345 (1976).
  [doi:10.1103/PhysRevA.14.2338](https://doi.org/10.1103/PhysRevA.14.2338)
- G. Benettin, L. Galgani, A. Giorgilli and J.-M. Strelcyn, "Lyapunov characteristic
  exponents for smooth dynamical systems and for Hamiltonian systems; a method for
  computing all of them", *Meccanica* 15(1), 9-20 and 21-30 (1980).
  [Part 1](https://doi.org/10.1007/BF02128236),
  [Part 2](https://doi.org/10.1007/BF02128237)
- DOP853 integrator: E. Hairer, S. P. Nørsett and G. Wanner, *Solving Ordinary
  Differential Equations I: Nonstiff Problems*, Springer (1993).
  [doi:10.1007/978-3-540-78862-1](https://doi.org/10.1007/978-3-540-78862-1)

Software:

- SciPy: P. Virtanen et al., *Nature Methods* 17, 261-272 (2020).
  [doi:10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2)
- NumPy: C. R. Harris et al., *Nature* 585, 357-362 (2020).
  [doi:10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2)
- pandas: W. McKinney, *Proceedings of the 9th Python in Science Conference*, 56-61
  (2010). [doi:10.25080/Majora-92bf1922-00a](https://doi.org/10.25080/Majora-92bf1922-00a)
- Matplotlib: J. D. Hunter, *Computing in Science & Engineering* 9(3), 90-95 (2007).
  [doi:10.1109/MCSE.2007.55](https://doi.org/10.1109/MCSE.2007.55)
