"""iLQR and DDP with control limits (Tassa, Mansard and Todorov, 2014).

Both improve a whole control sequence at once. A backward pass builds a quadratic model of the cost-to-go around the
current trajectory and returns, for every time step, a change of control plus a feedback gain; a forward pass applies
them with a line search. iLQR models the dynamics as linear around the trajectory. DDP also keeps their curvature
(second derivatives), which can cut the number of iterations at a higher cost per iteration.

Control limits are kept exactly: each time step's control change solves a small quadratic program with bounds
(projected Newton), and the feedback gain acts only on the controls that are not at a limit.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import derivatives, systems


@dataclass
class Cost:
    """0.5 (x - goal)' Q (x - goal) + 0.5 (u - u_ref)' R (u - u_ref) per step (times dt), and
    0.5 (x - goal)' Qf (x - goal) at the end.

    goal is one state, or one per time step (N+1, n) to follow a path; controls (N, m), if given, are the controls
    to stay close to (zero otherwise).
    """
    Q: np.ndarray
    R: np.ndarray
    Qf: np.ndarray
    goal: np.ndarray
    controls: np.ndarray = None

    def goal_at(self, t):
        return self.goal if self.goal.ndim == 1 else self.goal[t]

    def control_at(self, t, m):
        return np.zeros(m) if self.controls is None else self.controls[t]

    def running(self, x, u, dt, t=0):
        e, v = x - self.goal_at(t), u - self.control_at(t, len(u))
        return 0.5 * dt * (e @ self.Q @ e + v @ self.R @ v)

    def terminal(self, x, t=-1):
        e = x - self.goal_at(t)
        return 0.5 * e @ self.Qf @ e

    def total(self, xs, us, dt):
        return float(sum(self.running(x, u, dt, t) for t, (x, u) in enumerate(zip(xs[:-1], us))) + self.terminal(xs[-1], len(us)))


def box_qp(H, g, lower, upper, start, iterations=100):
    """min 0.5 x'Hx + g'x with lower <= x <= upper, by projected Newton. Returns (x, free mask, H on the free set),
    or (None, None, None) if H is not positive definite on the free set."""
    x = np.clip(start, lower, upper)
    value = lambda z: 0.5 * z @ H @ z + g @ z                           # noqa: E731
    free = np.ones(len(x), bool)
    for _ in range(iterations):
        gradient = g + H @ x
        clamped = ((x <= lower) & (gradient > 0)) | ((x >= upper) & (gradient < 0))
        free = ~clamped
        if not free.any():
            break
        Hf = H[np.ix_(free, free)]
        try:
            np.linalg.cholesky(Hf)
        except np.linalg.LinAlgError:
            return None, None, None
        target = x.copy()
        target[free] = np.linalg.solve(Hf, -(g[free] + H[np.ix_(free, clamped)] @ x[clamped]))
        direction = target - x
        if np.linalg.norm(direction) < 1e-10:
            break
        step, old = 1.0, value(x)
        while step > 1e-10:                                                   # Armijo search along the projected arc
            trial = np.clip(x + step * direction, lower, upper)
            if value(trial) <= old + 0.1 * gradient @ (trial - x):
                break
            step *= 0.5
        if np.linalg.norm(trial - x) < 1e-12:
            break
        x = trial
    return x, free, H[np.ix_(free, free)]


@dataclass
class Result:
    states: np.ndarray
    controls: np.ndarray
    gains: np.ndarray                    # (N, m, n) feedback around the final trajectory
    cost: float
    history: list = field(default_factory=list)     # (iteration, cost, seconds)
    converged: bool = False


def solve(system, cost, x0, controls, dt, second_order=False, iterations=200, tolerance=1e-7, step=systems.rk4, verbose=False, guide=None):
    """Optimise the control sequence (N, m) from x0. second_order=True gives DDP, otherwise iLQR.

    guide: optional (states (N+1, n), gains (N, m, n)) from an earlier solution. The first rollout then applies that
    feedback, u = controls + gains (x - states), instead of playing the controls blind. From a perturbed start an
    unstable system rolled out blind can fall over before the optimiser even begins (this matters for MPC)."""
    us = np.clip(np.array(controls, float), -system.limit, system.limit)
    lower, upper = np.full(system.inputs, -system.limit), np.full(system.inputs, system.limit)
    n, m, N = system.states, system.inputs, len(us)
    if guide is None:
        xs = systems.rollout(system, x0, us, dt) if step is systems.rk4 else _rollout(system, x0, us, dt, step)
    else:
        xs = np.empty((N + 1, n))
        xs[0] = x0
        for t in range(N):
            us[t] = np.clip(us[t] + guide[1][t] @ (xs[t] - guide[0][t]), lower, upper)
            xs[t + 1] = step(system, xs[t], us[t], dt)
    J = cost.total(xs, us, dt)
    mu, history, begin, converged = 1e-6, [(0, J, 0.0)], time.time(), False
    K = np.zeros((N, m, n))
    for iteration in range(1, iterations + 1):
        A, B = zip(*(derivatives.step_jacobians(system, dt, x, u, step) for x, u in zip(xs[:-1], us)))
        hessians = [derivatives.step_hessians(system, dt, x, u, step) for x, u in zip(xs[:-1], us)] if second_order else None
        while True:                                                           # backward pass, more regularisation until it works
            backward = _backward(cost, xs, us, A, B, hessians, dt, mu, lower, upper)
            if backward is not None:
                break
            mu = max(mu * 10, 1e-6)
            if mu > 1e10:
                return Result(xs, us, K, J, history, False)
        k, K, expected, _ = backward
        accepted = False
        for alpha in 0.5 ** np.arange(10):
            new_us = np.empty_like(us)
            new_xs = np.empty_like(xs)
            new_xs[0] = x0
            for t in range(N):
                new_us[t] = np.clip(us[t] + alpha * k[t] + K[t] @ (new_xs[t] - xs[t]), lower, upper)
                new_xs[t + 1] = step(system, new_xs[t], new_us[t], dt)
            new_J = cost.total(new_xs, new_us, dt)
            predicted = -(alpha * expected[0] + alpha ** 2 * expected[1])
            if np.isfinite(new_J) and new_J < J and (predicted <= 0 or (J - new_J) / predicted > 1e-4):
                accepted = True
                break
        if accepted:
            change = (J - new_J) / max(abs(J), 1e-12)
            xs, us, J = new_xs, new_us, new_J
            mu = max(mu / 4, 1e-8) if mu > 1e-8 else 0.0
            history.append((iteration, J, time.time() - begin))
            if verbose:
                print(iteration, J, mu)
            if change < tolerance:
                converged = True
                break
        else:
            mu = max(mu * 10, 1e-6)
            if mu > 1e10:
                break
    return Result(xs, us, K, J, history, converged)


def _rollout(system, x0, us, dt, step):
    xs = [np.asarray(x0, float)]
    for u in us:
        xs.append(step(system, xs[-1], u, dt))
    return np.array(xs)


def _backward(cost, xs, us, A, B, hessians, dt, mu, lower, upper):
    N, n, m = len(us), xs.shape[1], us.shape[1]
    Vx = cost.Qf @ (xs[-1] - cost.goal_at(N))
    Vxx = cost.Qf.copy()
    k, K = np.zeros((N, m)), np.zeros((N, m, n))
    expected = np.zeros(2)
    values = [None] * N + [Vxx.copy()]
    for t in range(N - 1, -1, -1):
        e = xs[t] - cost.goal_at(t)
        lx, lu, lxx, luu = dt * cost.Q @ e, dt * cost.R @ (us[t] - cost.control_at(t, m)), dt * cost.Q, dt * cost.R
        a, b = A[t], B[t]
        Qx, Qu = lx + a.T @ Vx, lu + b.T @ Vx
        Qxx, Quu, Qux = lxx + a.T @ Vxx @ a, luu + b.T @ Vxx @ b, b.T @ Vxx @ a
        regularised = Vxx + mu * np.eye(n)
        Quu_r, Qux_r = luu + b.T @ regularised @ b, b.T @ regularised @ a
        if hessians is not None:                                             # DDP: the dynamics' curvature too
            curvature = np.tensordot(Vx, hessians[t], axes=1)
            Qxx = Qxx + curvature[:n, :n]
            Quu, Qux = Quu + curvature[n:, n:], Qux + curvature[n:, :n]
            Quu_r, Qux_r = Quu_r + curvature[n:, n:], Qux_r + curvature[n:, :n]
        du, free, Hf = box_qp(0.5 * (Quu_r + Quu_r.T), Qu, lower - us[t], upper - us[t], k[min(t + 1, N - 1)])
        if du is None:
            return None
        k[t] = du
        if free.any():
            K[t][free] = -np.linalg.solve(Hf, Qux_r[free])
        Vx = Qx + K[t].T @ Quu @ k[t] + K[t].T @ Qu + Qux.T @ k[t]
        Vxx = Qxx + K[t].T @ Quu @ K[t] + K[t].T @ Qux + Qux.T @ K[t]
        Vxx = 0.5 * (Vxx + Vxx.T)
        values[t] = Vxx.copy()
        expected += np.array([k[t] @ Qu, 0.5 * k[t] @ Quu @ k[t]])
    return k, K, expected, values


def lqr(A, B, Q, R, iterations=2000):
    """Infinite-horizon discrete LQR gain by iterating the Riccati equation (for balancing at the top)."""
    P = Q.copy()
    for _ in range(iterations):
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        P_next = Q + A.T @ P @ (A - B @ K)
        if np.abs(P_next - P).max() < 1e-10 * np.abs(P).max():
            P = P_next
            break
        P = P_next
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A), P


def feedback(system, cost, xs, us, dt, step=systems.rk4, values=False):
    """Time-varying LQR gains around a finished trajectory: one backward pass with no regularisation. With
    values=True, also the cost-to-go matrices (N+1, n, n)."""
    A, B = zip(*(derivatives.step_jacobians(system, dt, x, u, step) for x, u in zip(xs[:-1], us)))
    lower, upper = np.full(system.inputs, -np.inf), np.full(system.inputs, np.inf)
    out = _backward(cost, xs, us, A, B, None, dt, 0.0, lower, upper)
    if out is None:
        raise ValueError("the cost-to-go is not convex around this trajectory")
    return (out[1], np.array(out[3])) if values else out[1]
