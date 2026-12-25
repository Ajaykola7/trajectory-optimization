"""Run a plan on a system that is not quite the model: open loop, with time-varying LQR feedback, or by re-planning
at every step (model predictive control). Once the plan's time is up, an LQR controller balances at the top.

The swing-up controllers run at the plan's rate (20 Hz). The balancing controller is a single matrix product, so it
runs at the simulation's rate (200 Hz): the acrobot's top is so unstable that it cannot be held at 20 Hz.
"""

from __future__ import annotations

import numpy as np

from . import derivatives, ilqr, systems


def angle_error(system, x):
    """x - goal with the angles wrapped into (-pi, pi]."""
    e = np.asarray(x, float) - system.goal
    angles = [1] if isinstance(system, systems.CartPole) else [0] if isinstance(system, systems.Pendulum) else [0, 1]
    e[angles] = (e[angles] + np.pi) % (2 * np.pi) - np.pi
    return e


_BALANCERS = {}


def balancer(model, dt):
    if (model, dt) not in _BALANCERS:
        A, B = derivatives.step_jacobians(model, dt, model.goal, np.zeros(model.inputs), systems.rk4)
        _BALANCERS[(model, dt)] = ilqr.lqr(A, B, np.diag([10.0] * (model.states // 2) + [1.0] * (model.states // 2)), np.eye(model.inputs), iterations=50000)[0]
    return _BALANCERS[(model, dt)]


class OpenLoop:
    def __init__(self, plan):
        self.plan = plan

    def __call__(self, k, x):
        return self.plan.controls[k]


class TimeVaryingLQR:
    def __init__(self, plan, gains):
        self.plan, self.gains = plan, gains

    def __call__(self, k, x):
        return self.plan.controls[k] + self.gains[k] @ (x - self.plan.states[k])


class TrackingMPC:
    """At every step, a few iLQR iterations re-plan the next `horizon` steps from the measured state, trying to stay
    close to the plan's states and controls, with the motor limits kept exactly. Warm-started from its last answer.

    Each re-plan's first rollout follows the last answer's feedback gains rather than its bare controls: over a
    long window an unstable system played blind from a perturbed state falls over before the optimiser starts.

    The window ends with the plan's own cost-to-go (the time-varying LQR value matrix at that time) as its terminal
    cost. For small errors that makes it solve exactly the problem time-varying LQR solves; it differs only where the
    dynamics' curvature or the motor limits matter. Two weaker designs failed in testing: re-planning the original
    swing-up problem (a window that ends before the swing does is charged for not being upright yet, and distorts the
    early controls), and a terminal cost equal to the running weight (too short-sighted: on the acrobot it lost to
    plain time-varying LQR).
    """

    def __init__(self, model, cost, plan, dt, horizon=20, iterations=2, guided=True):
        m = model.inputs
        self.guided = guided
        self.model, self.dt, self.iterations, self.horizon, self.Q, self.R = model, dt, iterations, horizon, cost.Q, cost.R
        gains, values = ilqr.feedback(model, cost, plan.states, plan.controls, dt, values=True)
        self.values = np.concatenate([values, np.repeat(values[-1:], horizon + 1, 0)])
        self.states = np.concatenate([plan.states, np.repeat(model.goal[None], horizon + 1, 0)])           # then stay upright
        self.reference = np.concatenate([plan.controls, np.zeros((horizon + 1, m))])
        self.controls = self.reference.copy()
        # Warm start: the last answer's trajectory and feedback; before the first answer, the plan's own.
        self.guide_states = self.states.copy()
        self.guide_gains = np.concatenate([gains, np.repeat(-balancer(model, dt)[None], horizon + 1, 0)])

    def __call__(self, k, x):
        window = slice(k, k + self.horizon)
        cost = ilqr.Cost(self.Q, self.R, self.values[k + self.horizon], self.states[k:k + self.horizon + 1], self.reference[window])
        guide = (self.guide_states[k:k + self.horizon + 1], self.guide_gains[window]) if self.guided else None
        result = ilqr.solve(self.model, cost, x, self.controls[window], self.dt, iterations=self.iterations, tolerance=0.0, guide=guide)
        self.guide_states[k:k + self.horizon + 1], self.guide_gains[window] = result.states, result.gains
        self.controls[window] = result.controls
        return result.controls[0]


def execute(truth, model, policy, x0, steps, dt, balance=3.0, substeps=10, noise=0.0, rng=None):
    """Fly the policy on the true system (simulated 10 times finer than the controller's rate), then balance.
    Success: every angle within 0.3 rad of upright when the swing-up ends (so the balancer is not left to swing it up
    by luck), within 0.1 rad for the whole last second, and the cart still on its rail. Returns (success, states every
    dt)."""
    rng = rng or np.random.default_rng(0)
    fine = dt / substeps
    K = balancer(model, fine)
    x, record = np.asarray(x0, float), [np.asarray(x0, float)]
    measure = lambda x: x + rng.normal(0, noise, len(x)) if noise else x                   # noqa: E731
    for k in range(steps + int(round(balance / dt))):
        if k < steps:
            u = np.clip(policy(k, measure(x)), -truth.limit, truth.limit)
        for _ in range(substeps):
            if k >= steps:
                u = np.clip(-K @ angle_error(model, measure(x)), -truth.limit, truth.limit)
            x = systems.rk4(truth, x, u, fine)
        record.append(x)
        if not np.all(np.isfinite(x)) or np.abs(x).max() > 1e3:
            return False, np.array(record)
    record = np.array(record)
    last = np.array([angle_error(model, s) for s in record[-int(round(1 / dt)):]])
    half = model.states // 2
    rail = not isinstance(model, systems.CartPole) or np.abs(record[:, 0]).max() < 2.0
    caught = np.abs(angle_error(model, record[steps])[:half]).max() < 0.3
    return bool(caught and np.abs(last[:, :half]).max() < 0.1 and rail), record
