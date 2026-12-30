# How long can a model predict the double pendulum?

This document explains how the models are compared, what they learn and what the results
mean. The physics is in [physics.md](physics.md) and the code is in
[`src/double_pendulum/ml/`](../src/double_pendulum/ml/).

**Short answer.** On new trajectories with energies like those of the training data, a
Hamiltonian neural network (HNN) predicts a chaotic pendulum for about 4.4 s, or 3.8
Lyapunov times. A standard network (MLP) reaches 2.8 s and XGBoost 0.4 s. Building the
physics into the model helped. Adding it as a penalty in the loss did not. With energies
above those of the training data, the median horizon of every learned model is below
0.3 s.

1. [Experiment](#1-experiment)
2. [Models](#2-models)
3. [Losses](#3-losses)
4. [Metrics](#4-metrics)
5. [Results](#5-results)
6. [Limitations](#6-limitations)
7. [References](#references)

## 1. Experiment

Every model answers the same question: given the state
$z = (\theta_1, \theta_2, p_1, p_2)$, what is $dz/dt$? The rest is shared, so the
differences come from the model:

- **Inputs:** $\sin\theta_i$, $\cos\theta_i$ and the momenta divided by their standard
  deviation. Sines and cosines make a full turn invisible to the model, as it should be.
- **Target:** the exact $dz/dt$, from the Hamilton equations of the simulator. This is an
  idealized case. With measured data the derivatives would have to be estimated, and they
  would contain noise.
- **Rollout:** the same RK4 integrator with a fixed step of 0.005 s. It starts from the
  initial state and only uses the predictions of the model.

### Split

The 400 trajectories of 12 s are split as a whole, never by instants. Consecutive states
are almost equal, so mixing them would leak the test data into the training data.

| Group | Initial energy | Train | Validation | Test | Chaotic in test |
| --- | --- | --- | --- | --- | --- |
| Low energy | below -10 J | 32 | 20 | 50 | 13 |
| High energy | -10 to 10 J | 97 | 20 | 50 | 50 |
| Extrapolation | above 10 J | 0 | 0 | 50 | 50 |

The other 81 trajectories above 10 J are not used.

### Selection

Each model tries 12 combinations of hyperparameters. The best one has the largest mean
horizon on the validation trajectories, where a horizon that is not reached counts as
12 s. The chosen networks are trained with three seeds. The test trajectories were
evaluated once, after every decision was made.

## 2. Models

| Model | What it learns | Chosen settings | Parameters |
| --- | --- | --- | --- |
| Persistence | Nothing: the state never changes | - | - |
| Exact equations | Nothing: the true equations with the same RK4 | - | - |
| XGBoost [1] | Each component of $dz/dt$, with trees | depth 10, 1000 trees per output | - |
| MLP | $dz/dt$ | 3 layers of 256 units | 134,404 |
| HNN [2] | A scalar $H_\phi(z)$ | 3 layers of 128 units | 34,049 |

The exact equations show the limit set by the integrator. No model that uses this
rollout can be expected to do better.

Both networks use tanh activations and share the same search grid, 50,000 steps of Adam
[3] and a cosine learning rate [4]. With equal layers they have almost the same number of
parameters. The search chose a smaller HNN, so its advantage does not come from its size.

### Hamiltonian neural network

The MLP predicts four independent numbers, and nothing forces them to be consistent with
each other. The HNN predicts only an energy $H_\phi(z)$ and obtains the derivatives from
the Hamilton equations, with automatic differentiation:

```math
\frac{d\theta_i}{dt} = \frac{\partial H_\phi}{\partial p_i} , \qquad
\frac{dp_i}{dt} = -\frac{\partial H_\phi}{\partial \theta_i} .
```

Whatever the network learns, its own energy is conserved in continuous time:

```math
\frac{dH_\phi}{dt} = \sum_i \left(
\frac{\partial H_\phi}{\partial \theta_i} \frac{\partial H_\phi}{\partial p_i}
- \frac{\partial H_\phi}{\partial p_i} \frac{\partial H_\phi}{\partial \theta_i}
\right) = 0 .
```

The conserved quantity is $H_\phi$, not the true energy $H$. Both are close only where the
network has learned well. The gradient is taken with respect to the physical angles and
momenta. The scaling of the inputs is part of $H_\phi$, so it does not break the
structure. A test replaces $H_\phi$ with the exact Hamiltonian and recovers the equations
of the simulator.

## 3. Losses

### Data loss

The error of each derivative is divided by its standard deviation $\sigma_j$ in the
training data, so that all four have the same weight:

```math
L_{data} = \text{mean} \left[ \left(
\frac{\dot z_j^{pred} - \dot z_j}{\sigma_j} \right)^2 \right] .
```

### Energy loss

In a conservative system the true energy does not change. The variants with energy loss
penalize its rate of change along the predicted derivative:

```math
L = L_{data} + \lambda_E L_{energy} , \qquad
L_{energy} = \frac{1}{P} \text{mean} \left[
\left( \nabla H \cdot \dot z^{pred} \right)^2 \right] .
```

$P$ is the mean over the training states of $\sum_j (\partial_j H \cdot \dot z_j)^2$, the
typical size of the terms that cancel each other. Both losses are therefore dimensionless.

**What this loss adds.** It uses the true Hamiltonian, so these models are shown as
separate variants. In this experiment, however, it adds no new information. The Hamilton
equations give $\nabla H$ from the exact derivatives, which are already the target. Since
$\nabla H \cdot \dot z = 0$ for the exact ones:

```math
\nabla H \cdot \dot z^{pred} = \nabla H \cdot \left( \dot z^{pred} - \dot z \right) .
```

The penalty is the same error as in the data loss, with more weight in one direction. It
could matter more with noisy or estimated derivatives, which were not tested here.

XGBoost needs the gradient and the Hessian of the loss. The custom objective uses the
exact gradient, checked with finite differences, and the diagonal of the Hessian.

## 4. Metrics

- **Prediction horizon:** first time at which the error exceeds $\delta_{\max} = 0.1$. The
  error uses the [norm of the Lyapunov analysis](physics.md#norm-in-phase-space), with
  angle differences wrapped to $[-\pi, \pi)$. It is also given in Lyapunov times, using
  the exponent of each trajectory, only for the trajectories that are clearly chaotic.
- **Energy drift:** largest $|E(t) - E(0)|$ of the true energy during the rollout, divided
  by 58.9 J. This is the largest possible difference of potential energy and, unlike the
  initial energy, it is never zero.
- **Derivative error:** root mean square of the scaled error of $dz/dt$ on the reference
  trajectory.

A model can conserve energy and still be wrong. Persistence conserves it perfectly and is
the worst predictor.

## 5. Results

The tables show the median over the 50 test trajectories of each group. For the networks,
they show the mean and the standard deviation of that median over three seeds.

**Prediction horizon [s]**

| Model | Low energy | High energy | Extrapolation |
| --- | --- | --- | --- |
| Persistence | 0.04 | 0.04 | 0.04 |
| XGBoost | 0.35 | 0.43 | 0.12 |
| MLP | 8.9 ± 0.5 | 2.8 ± 0.3 | 0.11 ± 0.02 |
| HNN | > 12 | 4.4 ± 0.3 | 0.22 ± 0.08 |
| Exact equations + RK4 | > 12 | > 12 | 9.1 |
| *With energy loss* | | | |
| XGBoost, $\lambda_E = 1$ | 0.39 | 0.46 | 0.13 |
| MLP, $\lambda_E = 0.01$ | 8.5 ± 0.05 | 2.9 ± 0.3 | 0.13 ± 0.03 |
| HNN, $\lambda_E = 0.01$ | > 12 | 4.3 ± 0.1 | 0.25 ± 0.02 |

"> 12" means that more than half of the trajectories stay below the threshold during the
whole simulation. This happens to 41 of 50 with the HNN at low energy, 17 of 50 with the
MLP and 50 of 50 with the exact equations. At high energy it happens to 1 of 50 with the
HNN, none with the MLP and 36 of 50 with the exact equations.

**Other metrics at high energy**

| Model | Horizon [Lyapunov times] | Energy drift | Derivative error |
| --- | --- | --- | --- |
| XGBoost | 0.34 | 12 % | 0.11 |
| MLP | 2.4 ± 0.2 | 0.45 ± 0.03 % | 0.0032 |
| HNN | 3.8 ± 0.2 | 0.022 ± 0.002 % | 0.0012 |
| Exact equations + RK4 | not reached | 0.00003 % | 0 |

![Median and quartiles of the prediction horizon of each model](figures/ml_horizon.png)

The dots are medians over all trajectories and seeds, and the lines are quartiles.
Hollow dots are the variants with energy loss.

### Does the physics help?

**In the structure, yes.** On the same trajectories, the HNN lasts 1.9 s longer than the
MLP at high energy (95 % interval: 1.4 to 2.4 s) and 2.9 s longer at low energy (2.2 to
3.5 s, with horizons capped at 12 s). It is better in 92 % of the high energy
trajectories. In validation it also beat the MLP in each of the 12 combinations of layers
and learning rate.

The gain in time is smaller than the gain in accuracy, as expected in a chaotic system.
The derivative error of the HNN is 2.6 times smaller. If errors grow as
$e^{\lambda t}$, that adds about $\ln(2.6) \approx 1$ Lyapunov time. The observed gain is
1.4.

![Median error of each model against time](figures/ml_error.png)

At high energy all the errors grow at a roughly similar rate, set by chaos. A better model starts
lower, but it does not grow more slowly.

**In the loss, no.** None of the differences between a model and its variant with energy
loss can be distinguished from zero. The largest is -0.19 s, with an interval from -0.64
to 0.26 s. In validation, small values of $\lambda_E$ change nothing and $\lambda_E = 10$
makes the horizon worse for the three models. It does not reduce the drift of the
networks either.

![Effect of the energy penalty on validation](figures/ml_lambda_energy.png)

Each dot is a seed. XGBoost has a single run, so its changes may be noise.

### Energy

![Median energy drift of each model against time](figures/ml_energy_drift.png)

The drift of the MLP and XGBoost accumulates with time. The drift of the HNN stays
constant, at about the difference between its energy and the true one. Even so, its
trajectories separate from the reference: the prediction moves to another trajectory
with almost the same energy.

### Extrapolation

This is the main negative result. Above 10 J the HNN is still the best learned model, but
it lasts only about 0.2 s, while the exact equations last 9.1 s. The structure guarantees
that some energy is conserved, not that it is the right one in a region without data.

The failure is gradual, which suggests that it is not an error in the code. The median
horizon falls as the energy moves away from the training range:

| Initial energy | 5 to 10 J | 10 to 12 J | 12 to 15 J | 15 to 20 J | Above 20 J |
| --- | --- | --- | --- | --- | --- |
| Test trajectories | 16 | 6 | 9 | 16 | 19 |
| HNN horizon [s] | 2.9 | 1.1 | 0.7 | 0.3 | 0.09 |
| MLP horizon [s] | 2.0 | 0.6 | 0.3 | 0.2 | 0.06 |

This breakdown was made after seeing the test results, to look for errors. It was not
used to change any model.

### One trajectory

![Reference simulation and the predictions of XGBoost, the MLP and the HNN](../assets/model_comparison.gif)

The gray pendulum is the reference. This is the high energy test trajectory with the
median horizon, averaged over the three models. It was chosen by that rule, not by eye.

## 6. Limitations

- **Exact derivatives without noise.** This is the best case for every model. The ranking
  could change with measured data.
- **Equal budget, not best possible models.** In a trial on validation, the MLP still
  improved with 100,000 steps instead of 50,000. The best MLP and XGBoost are at the edge
  of the grid, so larger ones might be better. With four times more trees, XGBoost only
  improved from 0.58 to 0.62 s.
- **One pendulum.** Masses and lengths are fixed. The models do not generalize to others.
- **Few trajectories at low energy in training:** 32, against 97 at high energy.
- **Simulated time of 12 s.** Longer horizons are only known to be longer than that.
- **RK4 is not symplectic.** It adds its own drift, but it is far smaller than the drift
  of the models.
- **Three seeds.** They show the variation between trainings only roughly. The intervals
  of the paired differences reflect the variation between trajectories, not seeds.
- **Lyapunov times.** The exponents are estimated over 550 s, but local growth during the
  first seconds can be different.

## References

1. T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System", *Proceedings of
   the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*,
   785-794 (2016). [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)
2. S. Greydanus, M. Dzamba and J. Yosinski, "Hamiltonian Neural Networks", *Advances in
   Neural Information Processing Systems* 32 (2019).
   [arXiv:1906.01563](https://doi.org/10.48550/arXiv.1906.01563)
3. D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization" (2014).
   [arXiv:1412.6980](https://doi.org/10.48550/arXiv.1412.6980)
4. I. Loshchilov and F. Hutter, "SGDR: Stochastic Gradient Descent with Warm Restarts"
   (2016). [arXiv:1608.03983](https://doi.org/10.48550/arXiv.1608.03983). Only the cosine
   decay is used here, without restarts.
5. A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning
   Library", *Advances in Neural Information Processing Systems* 32 (2019).
   [arXiv:1912.01703](https://doi.org/10.48550/arXiv.1912.01703)

Related work: A. Choudhary et al., "Physics-enhanced neural networks learn order and
chaos", *Physical Review E* 101, 062207 (2020),
[doi:10.1103/PhysRevE.101.062207](https://doi.org/10.1103/PhysRevE.101.062207), also
applies Hamiltonian networks to chaotic systems.
