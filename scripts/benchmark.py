"""Every number in the README.

    python3 scripts/benchmark.py solvers cartpole       iLQR, DDP and two collocation rules on the same swing-up
    python3 scripts/benchmark.py solvers acrobot
    python3 scripts/benchmark.py robustness cartpole    open loop, time-varying LQR and MPC on a system unlike the model
    python3 scripts/benchmark.py robustness acrobot
    python3 scripts/benchmark.py balance acrobot        how close to upright the balancing controller must start
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys
import time
import warnings

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trajopt import collocation, ilqr, mpc, systems  # noqa: E402

DT = 0.05
PROBLEMS = {
    "cartpole": dict(system=systems.CartPole(), seconds=4.0),
    "acrobot": dict(system=systems.Acrobot(), seconds=5.0),
}
COST = dict(Q=np.diag([0.1, 0.1, 0.01, 0.01]), R=np.eye(1) * 0.01, Qf=np.diag([100.0, 100.0, 10.0, 10.0]))


def problem(name):
    p = PROBLEMS[name]
    system = p["system"]
    return system, ilqr.Cost(goal=system.goal, **COST), int(round(p["seconds"] / DT))


def local_error(system, states, control_at, steps, fine=20):
    """How far each segment's plan is from the true dynamics: start at a knot, integrate the plan's own control
    finely for one step, compare with the next knot. Errors here are what an open-loop playback would amplify."""
    worst = 0.0
    for k in range(steps):
        x = states[k].copy()
        for i in range(fine):
            t = k * DT + (i + 0.5) * DT / fine
            x = systems.rk4(system, x, control_at(t), DT / fine)
        worst = max(worst, float(np.abs(x - states[k + 1]).max()))
    return worst


def solvers(name):
    system, cost, steps = problem(name)
    x0 = np.zeros(system.states)
    out = {}
    for label, second in (("iLQR", False), ("DDP", True)):
        begin = time.time()
        r = ilqr.solve(system, cost, x0, np.zeros((steps, 1)), DT, second_order=second, iterations=500)
        out[label] = {"cost": r.cost, "iterations": r.history[-1][0], "seconds": time.time() - begin, "converged": r.converged,
                      "end_error": float(np.abs(mpc.angle_error(system, r.states[-1])).max()), "max_control": float(np.abs(r.controls).max()),
                      "local_error": local_error(system, r.states, lambda t: r.controls[min(int(t / DT), steps - 1)], steps),
                      "history": r.history}
        print(name, label, {k: v for k, v in out[label].items() if k != "history"}, flush=True)
    for label, method in (("Collocation, trapezoid", "trapezoid"), ("Collocation, Hermite-Simpson", "hermite-simpson")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plan = collocation.solve(system, cost, x0, steps, DT, method)
        out[label] = {"cost": plan.cost, "iterations": plan.iterations, "seconds": plan.seconds, "converged": plan.success,
                      "end_error": float(np.abs(mpc.angle_error(system, plan.states[-1])).max()), "max_control": float(np.abs(plan.controls).max()),
                      "local_error": local_error(system, plan.states, plan.control_at, steps)}
        print(name, label, out[label], flush=True)
    return out


def mismatched(name, rng):
    """The real thing: masses off by up to 20% (acrobot: 10%) and friction the model does not have."""
    system = PROBLEMS[name]["system"]
    if name == "cartpole":
        return dataclasses.replace(system, cart_mass=system.cart_mass * rng.uniform(0.8, 1.2), pole_mass=system.pole_mass * rng.uniform(0.8, 1.2),
                                   cart_friction=rng.uniform(0, 0.5), pole_friction=rng.uniform(0, 0.01))
    return dataclasses.replace(system, m1=system.m1 * rng.uniform(0.9, 1.1), m2=system.m2 * rng.uniform(0.9, 1.1), friction=rng.uniform(0, 0.05))


def robustness(name, trials=30):
    system, cost, steps = problem(name)
    x0 = np.zeros(system.states)
    plan = ilqr.solve(system, cost, x0, np.zeros((steps, 1)), DT, iterations=500)
    gains = ilqr.feedback(system, cost, plan.states, plan.controls, DT)
    # The same swing-up planned with only 80% of the motor, so that the feedback has torque to spare.
    gentle = ilqr.solve(dataclasses.replace(system, limit=0.8 * system.limit), cost, x0, np.zeros((steps, 1)), DT, iterations=500)
    gentle_gains = ilqr.feedback(system, cost, gentle.states, gentle.controls, DT)
    print(name, "plan at 80% of the motor: end error", float(np.abs(mpc.angle_error(system, gentle.states[-1])).max()), flush=True)
    policies = {"Open loop": lambda: mpc.OpenLoop(plan), "Time-varying LQR": lambda: mpc.TimeVaryingLQR(plan, gains),
                "Tracking MPC (re-plan every step)": lambda: mpc.TrackingMPC(system, cost, plan, DT),
                "Time-varying LQR, plan at 80% of the motor": lambda: mpc.TimeVaryingLQR(gentle, gentle_gains),
                "Tracking MPC, plan at 80% of the motor": lambda: mpc.TrackingMPC(system, cost, gentle, DT),
                "Tracking MPC, 2 s window": lambda: mpc.TrackingMPC(system, cost, plan, DT, horizon=40),
                "Tracking MPC, 2 s window, first rollout blind": lambda: mpc.TrackingMPC(system, cost, plan, DT, horizon=40, guided=False)}
    out = {}
    for label, make in policies.items():
        nominal, _ = mpc.execute(system, system, make(), x0, steps, DT)
        wins, begin = 0, time.time()
        for trial in range(trials):
            rng = np.random.default_rng(trial)
            truth = mismatched(name, rng)
            ok, _ = mpc.execute(truth, system, make(), x0, steps, DT, noise=0.005, rng=rng)
            wins += ok
        out[label] = {"nominal": nominal, "success": wins / trials, "seconds_per_trial": (time.time() - begin) / trials}
        print(name, label, out[label], flush=True)
    return out


def balance(name, trials=20):
    """Start near upright (angles off by `spread`, rates by twice that), on a mismatched system with sensor noise, and
    let the LQR balancer try to hold it for 4 s, at 20 Hz and at 200 Hz."""
    system = PROBLEMS[name]["system"]
    out = {}
    for rate in (20, 200):
        dt = 1.0 / rate
        K = mpc.balancer(system, dt)
        for spread in (0.01, 0.02, 0.05):
            held = 0
            for trial in range(trials):
                rng = np.random.default_rng(100 + trial)
                truth = mismatched(name, rng)
                x = system.goal + rng.normal(0, [spread, spread, 2 * spread, 2 * spread])
                sub = max(1, int(round(dt / 0.005)))
                errors = []
                for _ in range(int(round(4 / dt))):
                    u = np.clip(-K @ mpc.angle_error(system, x + rng.normal(0, 0.005, 4)), -truth.limit, truth.limit)
                    for _ in range(sub):
                        x = systems.rk4(truth, x, u, dt / sub)
                    errors.append(mpc.angle_error(system, x))
                held += np.abs(np.array(errors)[-int(round(1 / dt)):, :2]).max() < 0.1
            out[f"{rate} Hz, {spread} rad"] = held / trials
            print(f"{name} balancing at {rate} Hz from {spread} rad: held {held}/{trials}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("solvers", "robustness", "balance"))
    parser.add_argument("system", choices=PROBLEMS)
    arguments = parser.parse_args()
    result = {"solvers": solvers, "robustness": robustness, "balance": balance}[arguments.what](arguments.system)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / f"results/{arguments.what}_{arguments.system}.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
