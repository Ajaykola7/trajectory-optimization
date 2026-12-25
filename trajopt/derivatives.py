"""Exact first derivatives by the complex step: f(x + i h e_j).imag / h equals df/dx_j to machine precision for any
h small enough, because no subtraction of nearly equal numbers happens. Second derivatives are central differences
of those exact first derivatives."""

from __future__ import annotations

import numpy as np

STEP = 1e-30


def jacobian(f, x):
    x = np.asarray(x, float)
    columns = []
    for j in range(len(x)):
        z = x.astype(complex)
        z[j] += 1j * STEP
        columns.append(np.imag(f(z)) / STEP)
    return np.stack(columns, -1)


def step_jacobians(system, dt, x, u, step):
    """A = d next / d x, B = d next / d u for the discrete step next = step(system, x, u, dt)."""
    n = len(x)
    J = jacobian(lambda z: step(system, z[:n], z[n:], dt), np.concatenate([x, u]))
    return J[:, :n], J[:, n:]


def step_hessians(system, dt, x, u, step, h=1e-5):
    """Second derivatives of the next state: (n, n+m, n+m), by central differences of the exact Jacobians."""
    z0 = np.concatenate([x, u])
    n = len(x)
    out = np.zeros((n, len(z0), len(z0)))
    for k in range(len(z0)):
        e = np.zeros(len(z0))
        e[k] = h
        up = jacobian(lambda z: step(system, z[:n], z[n:], dt), z0 + e)
        down = jacobian(lambda z: step(system, z[:n], z[n:], dt), z0 - e)
        out[:, :, k] = (up - down) / (2 * h)
    return 0.5 * (out + out.transpose(0, 2, 1))
