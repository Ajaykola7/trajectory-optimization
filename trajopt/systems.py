"""Underactuated systems: more joints than motors, so they must swing to get where they are going.

Every function is written so that it also works on complex numbers, which lets trajopt.derivatives get exact
derivatives by the complex-step method.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRAVITY = 9.81


@dataclass(frozen=True)
class CartPole:
    """A pole on a cart that slides along a rail; the motor pushes the cart. State (x, theta, x_dot, theta_dot),
    theta = 0 hanging down, theta = pi upright."""
    cart_mass: float = 1.0
    pole_mass: float = 0.3
    length: float = 0.5                     # m, pivot to the pole's mass
    cart_friction: float = 0.0              # N per m/s
    pole_friction: float = 0.0              # N m per rad/s
    limit: float = 10.0                     # N
    states, inputs = 4, 1
    goal = np.array([0.0, np.pi, 0.0, 0.0])
    state_bounds = np.array([[-2.0, 2.0], [-2 * np.pi, 3 * np.pi], [-10.0, 10.0], [-30.0, 30.0]])     # a 4 m rail

    def __call__(self, x, u):
        mc, mp, l = self.cart_mass, self.pole_mass, self.length
        _, theta, v, w = x[0], x[1], x[2], x[3]
        s, c = np.sin(theta), np.cos(theta)
        force = u[0] - self.cart_friction * v
        torque = -self.pole_friction * w
        # Equations of motion from the Lagrangian, solved for the two accelerations.
        mass = np.array([[mc + mp, mp * l * c], [mp * l * c, mp * l * l]], dtype=x.dtype)
        rhs = np.array([force + mp * l * w * w * s, torque - mp * GRAVITY * l * s], dtype=x.dtype)
        a, b = np.linalg.solve(mass, rhs)
        return np.array([v, w, a, b])

    def energy(self, x):
        mc, mp, l = self.cart_mass, self.pole_mass, self.length
        _, theta, v, w = x
        kinetic = 0.5 * (mc + mp) * v * v + mp * l * v * w * np.cos(theta) + 0.5 * mp * l * l * w * w
        return kinetic - mp * GRAVITY * l * np.cos(theta)


@dataclass(frozen=True)
class Acrobot:
    """Two links hanging from a fixed pivot, with a motor only at the elbow (Spong, 1995). State (q1, q2, q1_dot,
    q2_dot), q1 measured from straight down, q2 relative to the first link."""
    m1: float = 1.0
    m2: float = 1.0
    l1: float = 1.0
    lc1: float = 0.5
    lc2: float = 1.0
    I1: float = 0.083                       # about each link's centre of mass
    I2: float = 0.33
    friction: float = 0.0                   # N m per rad/s at both joints
    limit: float = 8.0                      # N m
    states, inputs = 4, 1
    goal = np.array([np.pi, 0.0, 0.0, 0.0])
    state_bounds = np.array([[-2 * np.pi, 3 * np.pi], [-2 * np.pi, 2 * np.pi], [-15.0, 15.0], [-30.0, 30.0]])

    def _mass(self, q2):
        c2 = np.cos(q2)
        i1, i2 = self.I1 + self.m1 * self.lc1 ** 2, self.I2 + self.m2 * self.lc2 ** 2
        coupling = self.m2 * self.l1 * self.lc2
        return np.array([[i1 + i2 + self.m2 * self.l1 ** 2 + 2 * coupling * c2, i2 + coupling * c2], [i2 + coupling * c2, i2]], dtype=np.asarray(q2).dtype)

    def __call__(self, x, u):
        q1, q2, w1, w2 = x[0], x[1], x[2], x[3]
        s1, s2, s12 = np.sin(q1), np.sin(q2), np.sin(q1 + q2)
        coupling = self.m2 * self.l1 * self.lc2
        coriolis = np.array([-coupling * s2 * (2 * w1 * w2 + w2 * w2), coupling * s2 * w1 * w1], dtype=x.dtype)
        gravity = np.array([-(self.m1 * self.lc1 + self.m2 * self.l1) * GRAVITY * s1 - self.m2 * GRAVITY * self.lc2 * s12,
                            -self.m2 * GRAVITY * self.lc2 * s12], dtype=x.dtype)
        torque = np.array([-self.friction * w1, u[0] - self.friction * w2], dtype=x.dtype)
        accel = np.linalg.solve(self._mass(q2), gravity - coriolis + torque)
        return np.array([w1, w2, accel[0], accel[1]])

    def energy(self, x):
        q1, q2, w1, w2 = x
        w = np.array([w1, w2])
        potential = -(self.m1 * self.lc1 + self.m2 * self.l1) * GRAVITY * np.cos(q1) - self.m2 * GRAVITY * self.lc2 * np.cos(q1 + q2)
        return 0.5 * w @ self._mass(q2) @ w + potential


@dataclass(frozen=True)
class Pendulum:
    """One pendulum with a motor at the pivot: the small case for tests."""
    mass: float = 1.0
    length: float = 1.0
    friction: float = 0.0
    limit: float = 3.0
    states, inputs = 2, 1
    goal = np.array([np.pi, 0.0])
    state_bounds = np.array([[-2 * np.pi, 3 * np.pi], [-30.0, 30.0]])

    def __call__(self, x, u):
        theta, w = x[0], x[1]
        return np.array([w, (u[0] - self.friction * w - self.mass * GRAVITY * self.length * np.sin(theta)) / (self.mass * self.length ** 2)])

    def energy(self, x):
        return 0.5 * self.mass * self.length ** 2 * x[1] ** 2 - self.mass * GRAVITY * self.length * np.cos(x[0])


def rk4(system, x, u, dt):
    """One fourth-order Runge-Kutta step with u held constant."""
    k1 = system(x, u)
    k2 = system(x + dt / 2 * k1, u)
    k3 = system(x + dt / 2 * k2, u)
    k4 = system(x + dt * k3, u)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def rollout(system, x0, controls, dt):
    xs = [np.asarray(x0, float)]
    for u in controls:
        xs.append(rk4(system, xs[-1], u, dt))
    return np.array(xs)
