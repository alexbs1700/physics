# Physics of the double pendulum

This document derives every equation used in the code. The equations of motion are in
[`physics.py`](../src/double_pendulum/physics.py) and the chaos analysis is in
[`lyapunov.py`](../src/double_pendulum/lyapunov.py).

1. [Coordinates and energies](#1-coordinates-and-energies)
2. [Euler-Lagrange equations](#2-euler-lagrange-equations)
3. [Hamiltonian formulation](#3-hamiltonian-formulation)
4. [Equivalence of both formulations](#4-equivalence-of-both-formulations)
5. [Small oscillations and normal modes](#5-small-oscillations-and-normal-modes)
6. [Chaos and predictability](#6-chaos-and-predictability)
7. [References](#references)

## 1. Coordinates and energies

Two point masses $m_1$ and $m_2$ hang from rigid, massless rods of lengths $l_1$ and
$l_2$. The motion is planar and frictionless. The angles $\theta_1$ and $\theta_2$ are
measured from the downward vertical, and $\omega_i = \dot\theta_i$. The pivot is the
origin and $y$ points upwards:

```math
\begin{aligned}
x_1 &= l_1 \sin\theta_1, & y_1 &= -l_1 \cos\theta_1, \\
x_2 &= x_1 + l_2 \sin\theta_2, & y_2 &= y_1 - l_2 \cos\theta_2 .
\end{aligned}
```

Differentiating with respect to time:

```math
\begin{aligned}
\dot x_1 &= l_1 \omega_1 \cos\theta_1, & \dot y_1 &= l_1 \omega_1 \sin\theta_1, \\
\dot x_2 &= \dot x_1 + l_2 \omega_2 \cos\theta_2, &
\dot y_2 &= \dot y_1 + l_2 \omega_2 \sin\theta_2 .
\end{aligned}
```

The squared speeds follow from the cosine of a difference. With
$\Delta = \theta_1 - \theta_2$, that is
$\cos\Delta = \cos\theta_1 \cos\theta_2 + \sin\theta_1 \sin\theta_2$:

```math
v_1^2 = l_1^2 \omega_1^2, \qquad
v_2^2 = l_1^2 \omega_1^2 + l_2^2 \omega_2^2 + 2 l_1 l_2 \omega_1 \omega_2 \cos\Delta .
```

With $M = m_1 + m_2$, the kinetic and potential energies are:

```math
T = \tfrac{1}{2} M l_1^2 \omega_1^2 + \tfrac{1}{2} m_2 l_2^2 \omega_2^2
  + m_2 l_1 l_2 \omega_1 \omega_2 \cos\Delta ,
```

```math
V = m_1 g y_1 + m_2 g y_2 = -M g l_1 \cos\theta_1 - m_2 g l_2 \cos\theta_2 .
```

The Lagrangian is $L = T - V$:

```math
L = \tfrac{1}{2} M l_1^2 \omega_1^2 + \tfrac{1}{2} m_2 l_2^2 \omega_2^2
  + m_2 l_1 l_2 \omega_1 \omega_2 \cos\Delta
  + M g l_1 \cos\theta_1 + m_2 g l_2 \cos\theta_2 .
```

## 2. Euler-Lagrange equations

Each coordinate satisfies:

```math
\frac{d}{dt} \frac{\partial L}{\partial \omega_i}
- \frac{\partial L}{\partial \theta_i} = 0 .
```

**First coordinate.** Since $\partial\Delta/\partial\theta_1 = 1$ and
$\dot\Delta = \omega_1 - \omega_2$:

```math
\frac{\partial L}{\partial \omega_1}
  = M l_1^2 \omega_1 + m_2 l_1 l_2 \omega_2 \cos\Delta ,
\qquad
\frac{\partial L}{\partial \theta_1}
  = -m_2 l_1 l_2 \omega_1 \omega_2 \sin\Delta - M g l_1 \sin\theta_1 ,
```

```math
\frac{d}{dt} \frac{\partial L}{\partial \omega_1}
  = M l_1^2 \dot\omega_1 + m_2 l_1 l_2 \dot\omega_2 \cos\Delta
  - m_2 l_1 l_2 \omega_2 (\omega_1 - \omega_2) \sin\Delta .
```

The terms in $\omega_1 \omega_2$ cancel. Dividing by $l_1$:

```math
M l_1 \dot\omega_1 + m_2 l_2 \dot\omega_2 \cos\Delta
  + m_2 l_2 \omega_2^2 \sin\Delta + M g \sin\theta_1 = 0 . \tag{1}
```

**Second coordinate.** Now $\partial\Delta/\partial\theta_2 = -1$:

```math
\frac{\partial L}{\partial \omega_2}
  = m_2 l_2^2 \omega_2 + m_2 l_1 l_2 \omega_1 \cos\Delta ,
\qquad
\frac{\partial L}{\partial \theta_2}
  = m_2 l_1 l_2 \omega_1 \omega_2 \sin\Delta - m_2 g l_2 \sin\theta_2 ,
```

```math
\frac{d}{dt} \frac{\partial L}{\partial \omega_2}
  = m_2 l_2^2 \dot\omega_2 + m_2 l_1 l_2 \dot\omega_1 \cos\Delta
  - m_2 l_1 l_2 \omega_1 (\omega_1 - \omega_2) \sin\Delta .
```

Cancelling again and dividing by $m_2 l_2$:

```math
l_2 \dot\omega_2 + l_1 \dot\omega_1 \cos\Delta
  - l_1 \omega_1^2 \sin\Delta + g \sin\theta_2 = 0 . \tag{2}
```

**Solving for the accelerations.** Equation (2) gives:

```math
l_2 \dot\omega_2 = l_1 \omega_1^2 \sin\Delta - g \sin\theta_2
  - l_1 \dot\omega_1 \cos\Delta . \tag{3}
```

Substituting (3) into (1), the coefficient of $l_1 \dot\omega_1$ becomes
$M - m_2 \cos^2\Delta = m_1 + m_2 \sin^2\Delta$, so:

```math
\boxed{
\dot\omega_1 = \frac{
  -m_2 \sin\Delta \left( l_1 \omega_1^2 \cos\Delta + l_2 \omega_2^2 \right)
  - M g \sin\theta_1 + m_2 g \sin\theta_2 \cos\Delta
}{l_1 \left( m_1 + m_2 \sin^2\Delta \right)}
}
```

Substituting this result back into (3), and using
$m_1 + m_2 \sin^2\Delta + m_2 \cos^2\Delta = M$:

```math
\boxed{
\dot\omega_2 = \frac{
  M l_1 \omega_1^2 \sin\Delta + m_2 l_2 \omega_2^2 \sin\Delta \cos\Delta
  + M g \left( \sin\theta_1 \cos\Delta - \sin\theta_2 \right)
}{l_2 \left( m_1 + m_2 \sin^2\Delta \right)}
}
```

The denominators never vanish because $m_1 > 0$. Together with
$\dot\theta_i = \omega_i$, these are the four first-order equations in
`euler_lagrange_derivatives`.

## 3. Hamiltonian formulation

**Canonical momenta.** By definition $p_i = \partial L / \partial \omega_i$:

```math
\begin{pmatrix} p_1 \\ p_2 \end{pmatrix}
= A \begin{pmatrix} \omega_1 \\ \omega_2 \end{pmatrix},
\qquad
A = \begin{pmatrix}
  M l_1^2 & m_2 l_1 l_2 \cos\Delta \\
  m_2 l_1 l_2 \cos\Delta & m_2 l_2^2
\end{pmatrix} .
```

This is `velocities_to_momenta`. The determinant is
$\det A = m_2 l_1^2 l_2^2 (m_1 + m_2 \sin^2\Delta) > 0$, so the conversion is always
invertible. The inverse is `momenta_to_velocities`:

```math
\omega_1 = \frac{l_2 p_1 - l_1 p_2 \cos\Delta}
  {l_1^2 l_2 \left( m_1 + m_2 \sin^2\Delta \right)} ,
\qquad
\omega_2 = \frac{M l_1 p_2 - m_2 l_2 p_1 \cos\Delta}
  {m_2 l_1 l_2^2 \left( m_1 + m_2 \sin^2\Delta \right)} . \tag{4}
```

**Legendre transform.** The Hamiltonian is $H = \sum_i p_i \omega_i - L$, written in
terms of angles and momenta. The kinetic energy is
$T = \tfrac{1}{2} \omega^\top A \omega$, so $\sum_i p_i \omega_i = 2T$ and
$H = 2T - (T - V) = T + V$, the total energy. Using $\omega = A^{-1} p$:

```math
H = \frac{
  m_2 l_2^2 p_1^2 + M l_1^2 p_2^2 - 2 m_2 l_1 l_2 p_1 p_2 \cos\Delta
}{2 m_2 l_1^2 l_2^2 \left( m_1 + m_2 \sin^2\Delta \right)}
  - M g l_1 \cos\theta_1 - m_2 g l_2 \cos\theta_2 .
```

$H$ does not depend explicitly on time, so the energy is conserved. The tests use this
as a check of the integration.

**Hamilton's equations.** They are $\dot\theta_i = \partial H / \partial p_i$ and
$\dot p_i = -\partial H / \partial \theta_i$. The first pair is equation (4). For the
second pair, take the differential of $H = \sum_i p_i \omega_i - L$. The terms in
$d\omega_i$ cancel because $p_i = \partial L / \partial \omega_i$, which leaves:

```math
\left. \frac{\partial H}{\partial \theta_i} \right|_{p}
= - \left. \frac{\partial L}{\partial \theta_i} \right|_{\omega} .
```

The derivatives of $L$ are already in section 2, so:

```math
\boxed{
\begin{aligned}
\dot p_1 &= -m_2 l_1 l_2 \omega_1 \omega_2 \sin\Delta - M g l_1 \sin\theta_1 , \\
\dot p_2 &= \phantom{-} m_2 l_1 l_2 \omega_1 \omega_2 \sin\Delta
  - m_2 g l_2 \sin\theta_2 .
\end{aligned}
}
```

Here $\omega_1$ and $\omega_2$ stand for the functions of
$(\theta_1, \theta_2, p_1, p_2)$ in equation (4). This is `hamilton_derivatives`.

## 4. Equivalence of both formulations

The relation $p = A(\theta) \omega$ is a smooth, invertible change of variables, so
each state in one formulation corresponds to exactly one state in the other. The
dynamics also agree. Hamilton's first pair is the inverse of the definition of the
momenta, and the second pair says:

```math
\dot p_i = -\frac{\partial H}{\partial \theta_i}
= \frac{\partial L}{\partial \theta_i}
\quad \Longleftrightarrow \quad
\frac{d}{dt} \frac{\partial L}{\partial \omega_i}
= \frac{\partial L}{\partial \theta_i} ,
```

which is the Euler-Lagrange equation. Both therefore describe the same trajectories.
Numerically they round differently, and chaos amplifies that difference, so the test
compares them only over a short interval.

## 5. Small oscillations and normal modes

For small angles and velocities, keep terms up to second order in $L$, which means
$\cos\Delta \to 1$ in the kinetic term. Equations (1) and (2), multiplied by $l_1$ and
$m_2 l_2$, become $A_0 \ddot\theta + K \theta = 0$ with:

```math
A_0 = \begin{pmatrix} M l_1^2 & m_2 l_1 l_2 \\ m_2 l_1 l_2 & m_2 l_2^2 \end{pmatrix},
\qquad
K = \begin{pmatrix} M g l_1 & 0 \\ 0 & m_2 g l_2 \end{pmatrix} .
```

A normal mode $\theta(t) = a \cos(\Omega t)$ requires $\det(K - \Omega^2 A_0) = 0$:

```math
m_1 l_1 l_2 \Omega^4 - M g (l_1 + l_2) \Omega^2 + M g^2 = 0 .
```

For $m_1 = m_2$ and $l_1 = l_2 = l$ this reduces to
$l^2 \Omega^4 - 4 g l \Omega^2 + 2 g^2 = 0$, so:

```math
\Omega_\pm^2 = \left( 2 \pm \sqrt{2} \right) \frac{g}{l} .
```

Equation (2) then gives the mode shapes from
$a_2 (g - l \Omega^2) = l \Omega^2 a_1$:

- Slow mode, $\Omega_-$: $a_2 = \sqrt{2} a_1$. Both masses swing in phase.
- Fast mode, $\Omega_+$: $a_2 = -\sqrt{2} a_1$. They swing in antiphase.

The tests start the full nonlinear simulation in each mode shape, with an amplitude of
about $10^{-3}$ rad, and compare the measured frequency with $\Omega_\pm$.

## 6. Chaos and predictability

### Lyapunov exponent

The system is deterministic, but at sufficiently high energy nearby trajectories
separate exponentially, as measured experimentally by Shinbrot et al. [1]. The largest
Lyapunov exponent $\lambda$ is the mean rate of that separation:

```math
\lambda = \lim_{t \to \infty} \lim_{\delta(0) \to 0}
\frac{1}{t} \ln \frac{\delta(t)}{\delta(0)} .
```

The Lyapunov time $1/\lambda$ is the time in which a small error grows by a factor $e$.

### Norm in phase space

Angles and angular velocities have different units, so adding their squares directly is
not meaningful. The code scales the velocities with
$\omega_0 = \sqrt{g / l_1}$:

```math
\delta = \sqrt{
  \Delta\theta_1^2 + \Delta\theta_2^2
  + \left( \frac{\Delta\omega_1}{\omega_0} \right)^2
  + \left( \frac{\Delta\omega_2}{\omega_0} \right)^2
} .
```

Here $\Delta\theta_i$ and $\Delta\omega_i$ are differences between the two trajectories.
`delta_0` and `delta_max` are measured with this norm. The value of $\lambda$ does not
depend on this choice, because all norms in a finite-dimensional space are equivalent
and a constant factor vanishes in the limit. The prediction horizon does depend on it.

### Benettin's method

The separation cannot be followed for long, because it saturates at the size of the
accessible phase space. Following Benettin et al. [2, 3], the code renormalizes it:

1. Start two trajectories separated by $\delta_0$.
2. Integrate both for an interval $\tau$ and measure the separation $\delta_k$.
3. Move the second trajectory back to a distance $\delta_0$ from the first, keeping the
   direction of the separation.
4. Repeat, discard an initial transient, and average over the remaining $N$ intervals:

```math
\lambda \approx \frac{1}{N \tau} \sum_{k=1}^{N} \ln \frac{\delta_k}{\delta_0} .
```

During the transient the separation aligns with the fastest growing direction. Both
trajectories are integrated as one system of eight equations. They share their time
steps, so their integration errors nearly cancel in the difference.

### When is the exponent clearly positive?

In a regular orbit the separation grows about linearly in time. A finite simulation then
gives $\lambda \approx \ln(t) / t$, which is small but positive, so comparing with zero
is not enough. The code returns a Lyapunov time only if $\lambda$ exceeds both:

- a minimum value, well above $\ln(t) / t$ for the configured time, and
- a minimum number of standard errors, estimated from the means of consecutive blocks.

These are practical criteria, not a proof of chaos. The exponent also depends on the
initial condition: at the same energy, regular and chaotic orbits can coexist.

### Prediction horizon

While the error is small it grows as $\delta(t) \approx \delta_0 e^{\lambda t}$. It
reaches the tolerable value $\delta_{\max}$ at:

```math
t \approx \frac{1}{\lambda} \ln \frac{\delta_{\max}}{\delta_0} .
```

The dependence on $\delta_0$ is logarithmic: making the initial error ten times smaller
adds only $\ln(10) / \lambda \approx 2.3 / \lambda$ to the horizon. This is an estimate
based on a mean rate. The growth rate varies along the trajectory, so individual
horizons are scattered around it.

### Consequence for the simulated data

The same argument applies to the integrator, whose local errors act as small
perturbations. Energy conservation does not reveal this, because an error along the
energy surface leaves the energy unchanged. Reintegrating the default dataset with
`rtol = atol = 1e-13` instead of `1e-11`, 30 of the 100 trajectories differ by more
than 0.1 rad in the angles before 20 s, the earliest at 13.6 s. After that point a
trajectory still conserves energy, but it should not be taken as the exact solution for
its initial condition.

## References

1. T. Shinbrot, C. Grebogi, J. Wisdom and J. A. Yorke, "Chaos in a double pendulum",
   *American Journal of Physics* 60(6), 491-499 (1992).
   [doi:10.1119/1.16860](https://doi.org/10.1119/1.16860)
2. G. Benettin, L. Galgani and J.-M. Strelcyn, "Kolmogorov entropy and numerical
   experiments", *Physical Review A* 14(6), 2338-2345 (1976).
   [doi:10.1103/PhysRevA.14.2338](https://doi.org/10.1103/PhysRevA.14.2338)
3. G. Benettin, L. Galgani, A. Giorgilli and J.-M. Strelcyn, "Lyapunov characteristic
   exponents for smooth dynamical systems and for Hamiltonian systems; a method for
   computing all of them", *Meccanica* 15(1) (1980). Part 1: Theory, 9-20,
   [doi:10.1007/BF02128236](https://doi.org/10.1007/BF02128236). Part 2: Numerical
   application, 21-30, [doi:10.1007/BF02128237](https://doi.org/10.1007/BF02128237)
