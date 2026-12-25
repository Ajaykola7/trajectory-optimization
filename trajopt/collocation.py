"""Direct collocation: states and controls at every knot are all unknowns of one big constrained optimisation, and
the dynamics become equality constraints ("defects") between neighbouring knots (Hargraves and Paris, 1987; Kelly,
2017). The solver may pass through states that break the dynamics on its way, which can make hard problems easier;
the price is a large nonlinear program and a plan that only satisfies the dynamics as well as the collocation rule.

trapezoid:       x[k+1] - x[k] = h/2 (f[k] + f[k+1]),                            controls linear between knots
hermite-simpson: x[k+1] - x[k] = h/6 (f[k] + 4 f[mid] + f[k+1]),                controls quadratic through the midpoint
                 with x[mid] = (x[k] + x[k+1]) / 2 + h/8 (f[k] - f[k+1])
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from . import derivatives


@dataclass
class Plan:
    states: np.ndarray          # (N+1, n) at the knots
    controls: np.ndarray        # (N+1, m) at the knots
    middles: np.ndarray         # (N, m) at the segment midpoints (Hermite-Simpson only)
    cost: float
    seconds: float
    iterations: int
    success: bool
    method: str
    dt: float

    def control_at(self, t):
        """The control the plan means at time t: linear (trapezoid) or quadratic (Hermite-Simpson) between knots."""
        k = min(int(t / self.dt), len(self.controls) - 2)
        s = t / self.dt - k
        a, b = self.controls[k], self.controls[k + 1]
        if self.method == "trapezoid":
            return a + s * (b - a)
        c = self.middles[k]
        return a * (1 - s) * (1 - 2 * s) + c * 4 * s * (1 - s) + b * s * (2 * s - 1)


def _segment(system, cost, h, method, n, m):
    """A function of one segment's variables giving (its defect, its running cost)."""
    def run(z):
        x0, x1, u0, u1 = z[:n], z[n:2 * n], z[2 * n:2 * n + m], z[2 * n + m:2 * n + 2 * m]
        f0, f1 = system(x0, u0), system(x1, u1)
        l0, l1 = cost.running(x0, u0, 1.0), cost.running(x1, u1, 1.0)
        if method == "trapezoid":
            return np.concatenate([x1 - x0 - h / 2 * (f0 + f1), [h / 2 * (l0 + l1)]])
        uc = z[2 * n + 2 * m:]
        xc = (x0 + x1) / 2 + h / 8 * (f0 - f1)
        fc = system(xc, uc)
        return np.concatenate([x1 - x0 - h / 6 * (f0 + 4 * fc + f1), [h / 6 * (l0 + 4 * cost.running(xc, uc, 1.0) + l1)]])
    return run


def solve(system, cost, x0, steps, dt, method="hermite-simpson", initial=None, iterations=1000, state_bounds=None):
    """state_bounds: (n, 2) limits on the states at the knots. Without them the solver can wander off to huge states
    on its way and never come back."""
    n, m = system.states, system.inputs
    mid = m if method == "hermite-simpson" else 0
    size = (steps + 1) * (n + m) + steps * mid
    X = slice(0, (steps + 1) * n)
    U = slice((steps + 1) * n, (steps + 1) * (n + m))
    C = slice((steps + 1) * (n + m), size)
    segment = _segment(system, cost, dt, method, n, m)

    def unpack(z):
        return z[X].reshape(steps + 1, n), z[U].reshape(steps + 1, m), z[C].reshape(steps, m) if mid else np.zeros((steps, m))

    def indices(k):
        return np.concatenate([np.arange(k * n, (k + 2) * n), (steps + 1) * n + np.arange(k * m, (k + 2) * m),
                               (steps + 1) * (n + m) + np.arange(k * mid, (k + 1) * mid)]).astype(int)

    cache = {}

    def evaluate(z):
        key = z.tobytes()
        if key not in cache:
            cache.clear()
            defects, objective = np.zeros(steps * n), 0.0
            jacobian, gradient = np.zeros((steps * n, size)), np.zeros(size)
            for k in range(steps):
                idx = indices(k)
                local = z[idx]
                values = segment(local)
                J = derivatives.jacobian(segment, local)
                defects[k * n:(k + 1) * n] = values[:n]
                jacobian[k * n:(k + 1) * n, idx] = J[:n]
                objective += values[n]
                gradient[idx] += J[n]
            xs = z[X].reshape(steps + 1, n)
            objective += cost.terminal(xs[-1])
            gradient[steps * n:(steps + 1) * n] += cost.Qf @ (xs[-1] - cost.goal)
            cache[key] = (objective, gradient, defects, jacobian)
        return cache[key]

    if initial is None:                                                      # straight line from start to goal, no force
        states = np.linspace(x0, cost.goal, steps + 1)
        z0 = np.concatenate([states.ravel(), np.zeros((steps + 1) * m + steps * mid)])
    else:
        z0 = initial
    start_rows = np.zeros((n, size))
    start_rows[:, :n] = np.eye(n)
    constraints = [{"type": "eq", "fun": lambda z: evaluate(z)[2], "jac": lambda z: evaluate(z)[3]},
                   {"type": "eq", "fun": lambda z: z[:n] - x0, "jac": lambda z: start_rows}]
    limits = state_bounds if state_bounds is not None else system.state_bounds
    bounds = [tuple(limits[i]) for _ in range(steps + 1) for i in range(n)] + [(-system.limit, system.limit)] * ((steps + 1) * m + steps * mid)
    begin = time.time()
    result = minimize(lambda z: evaluate(z)[0], z0, jac=lambda z: evaluate(z)[1], constraints=constraints, bounds=bounds,
                      method="SLSQP", options={"maxiter": iterations, "ftol": 1e-9})
    xs, us, uc = unpack(result.x)
    feasible = np.abs(evaluate(result.x)[2]).max() < 1e-6
    return Plan(xs, us, uc, float(result.fun), time.time() - begin, int(result.nit), bool(result.success and feasible), method, dt)
