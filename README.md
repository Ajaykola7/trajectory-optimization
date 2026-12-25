# trajectory-optimization

Swinging up a cart-pole and an acrobot with limited motors: iLQR and DDP with exact control limits, direct
collocation with two integration rules, and three ways to run the plan on a system that is not quite the model
(open loop, time-varying LQR, tracking MPC). Derivatives come from the complex-step method, exact to machine
precision with no hand-written Jacobians.

![Swing-ups, convergence, and success on mismatched systems](docs/overview.png)

## Results

**The systems.** A cart-pole (1 kg cart, 0.3 kg pole mass 0.5 m from the pivot, cart force up to 10 N, swing-up in
4 s) and an acrobot (two 1 kg links hanging from a pivot, motor only at the elbow, up to 8 N m, swing-up in 5 s).
Neither motor can lift the pole or the links straight up, so both have to swing. Control steps of 50 ms.

### Four ways to plan the same swing-up

Same cost on both (small weights on distance from upright and on force, a large one on the final state):

| | Method | Plan's cost | Iterations | Time | Dynamics error per step |
|---|---|---|---|---|---|
| Cart-pole | iLQR | 1.072 | 222 | 6 s | 0.0004 |
| | DDP | 1.072 | 131 | 25 s | 0.0004 |
| | Collocation, trapezoid | 1.058 | 507 | 90 s | 0.036 |
| | Collocation, Hermite-Simpson | 1.056 | 861 | 247 s | 0.0003 |
| Acrobot | iLQR | 2.706 | 234 | 10 s | 0.024 |
| | DDP | 2.706 | 266 | 79 s | 0.024 |
| | Collocation, trapezoid | 2.380 | 920 | 325 s | **1.03** |
| | Collocation, Hermite-Simpson | 2.429 | 1,000 (limit) | 586 s | 0.0045 |

"Dynamics error per step" is how far each step of the plan is from the true dynamics: start at one knot, integrate
finely with the plan's own controls for one step, and compare with the next knot (largest state difference).

- **All four reach the top within 0.011** (in any state) and use the full motor, but they do not plan equally well.
  **The trapezoid rule's acrobot plan looks cheapest only because it is wrong**: its steps miss the true dynamics by
  up to 1.03 (radians or rad/s), so it is a plan for a system that does not exist. Hermite-Simpson matches the
  dynamics best of all here (iLQR's own fourth-order Runge-Kutta step at 50 ms is less accurate on the acrobot).
- **DDP needs fewer iterations than iLQR on the cart-pole (131 vs 222) but not on the acrobot (266 vs 234)**, and
  each DDP iteration costs several times more, for the second derivatives of the dynamics. Both reach the same cost.
- The costs are each method's own sum over the plan (iLQR adds up steps, collocation uses its rule's quadrature), so
  they are close measures of the same cost, not identical ones.
- Collocation's times are for SciPy's SLSQP with dense matrices; a sparse interior-point solver (IPOPT) would be far
  faster. All times were measured with other jobs running on the same machine, so compare ratios, not seconds.
- Hermite-Simpson on the acrobot stopped at the 1,000-iteration limit, close to but not at convergence.

### Running the plan on a system that is not quite the model

Each run draws a new "true" system: cart-pole masses off by up to 20% and cart and pole friction the model does not
have; acrobot link masses off by up to 10% and unmodelled joint friction. States are measured with noise (0.005).
The plan is executed for its 4 or 5 s, then an LQR controller holds the top. Success means within 0.3 rad of
upright when the swing ends, and within 0.1 rad for the whole last second. 30 runs each:

| How the plan is run | Cart-pole | Acrobot |
|---|---|---|
| Open loop (play the plan's controls) | 0% | 0% |
| Time-varying LQR around the plan | 60% | 70% |
| Tracking MPC (re-plan every step) | 90% | **100%** |
| Time-varying LQR, plan made with 80% of the motor | 97% | **100%** |
| Tracking MPC, plan made with 80% of the motor | **100%** | **100%** |
| Tracking MPC, 2 s window | 93% | 97% |
| Tracking MPC, 2 s window, first rollout played blind | 0% | 0% |

- **Open loop never works**, and on the acrobot it does not even work on the exact model: the plan's 50 ms steps and
  the finer simulation differ slightly, and the swing amplifies it.
- **A plan that uses the whole motor leaves feedback nothing to correct with.** Both swing-ups ride the motor limit
  for much of the time. Planning with 80% of it, and keeping 20% for feedback, takes time-varying LQR from 60% to
  97% and from 70% to 100%.
- **Tracking MPC handles the limits directly**: every 50 ms it re-optimises the next second to stay close to the plan,
  with the motor limits as hard bounds, so it does well even on the full-motor plan. In Python each re-plan takes
  14 to 17 ms, inside the 50 ms step.
- Balancing the acrobot at the top needs a faster loop (200 Hz) than the swing-up (20 Hz). Starting near upright on
  a mismatched acrobot with sensor noise, 20 tries each, the LQR held it this often:

  | Start this far from upright | 0.01 rad | 0.02 rad | 0.05 rad |
  |---|---|---|---|
  | Balancing at 20 Hz | 8 of 20 | 8 of 20 | 2 of 20 |
  | Balancing at 200 Hz | 20 of 20 | 19 of 20 | 9 of 20 |

  With these motor limits the swing-up has to deliver it within about 0.02 rad.

### Getting MPC right took three tries

The table's MPC is the third design. The first two lost to plain time-varying LQR, and the reasons are worth keeping:

1. **Re-planning the original swing-up over a short window** fails because a window that ends before the swing does
   is charged for not being upright yet. It cannot be, and the attempt distorts its early controls.
2. **Tracking the plan with a made-up terminal cost** was short-sighted. The fix is to end each window with the
   plan's own cost-to-go (the time-varying LQR value matrix at that time); then, for small errors, MPC solves exactly
   the problem time-varying LQR solves, and only differs where the motor limits or the curvature of the dynamics
   matter.
3. **Even then, longer windows made it worse.** The cause: each re-plan began by playing its previous controls blind
   from the measured state, and over 2 s an unstable system falls over before the optimiser starts. Starting that
   first rollout with the previous answer's feedback gains fixed it. The last two rows of the table show the
   difference with a 2 s window: 0% blind, 93% and 97% guided. A test checks the guided rollout too.

## How it works

| File | What it does |
|---|---|
| [`trajopt/systems.py`](trajopt/systems.py) | Cart-pole, acrobot (Spong) and pendulum, written so they also run on complex numbers; fourth-order Runge-Kutta |
| [`trajopt/derivatives.py`](trajopt/derivatives.py) | Complex-step Jacobians of one integration step; second derivatives by central differences of those |
| [`trajopt/ilqr.py`](trajopt/ilqr.py) | iLQR and DDP (Tassa, Mansard and Todorov, 2014): backward pass with Levenberg-Marquardt regularisation, a box-constrained QP (projected Newton) for each step's control change so that limits hold exactly, feedback only on controls not at a limit, a forward pass with a line search, and an optional guided first rollout; also time-varying LQR gains and value matrices around a finished plan, and infinite-horizon LQR |
| [`trajopt/collocation.py`](trajopt/collocation.py) | Direct collocation with the trapezoid or Hermite-Simpson rule, defects as equality constraints, derivatives per segment by complex step, SciPy SLSQP with state and control bounds |
| [`trajopt/mpc.py`](trajopt/mpc.py) | Open loop, time-varying LQR, tracking MPC, the 200 Hz balancer, and the harness that runs them on a mismatched system |

**Complex step.** For an analytic function, f(x + ih)'s imaginary part divided by h is the derivative, with no
subtraction of nearly equal numbers, so h can be 1e-30 and the result is exact to machine precision. The dynamics
just have to be written so that they work on complex numbers (NumPy's sine, cosine and linear solve all do).

## Limits

- Two small systems with four states and one motor. The methods scale, but this code (dense matrices, Python loops)
  would not without work.
- The model mismatch is in masses and friction only; real systems also have motor dynamics, backlash, delays and
  flexible parts.
- Success rates come from 30 runs each: a difference of one or two runs (3 to 7 points) is within the noise.
- The cost weights were chosen once by hand and used for every method.

## Run it

Python 3.9 or later. No data needed.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
python3 scripts/benchmark.py solvers cartpole       # a few minutes
python3 scripts/benchmark.py solvers acrobot        # about 15 minutes (collocation is slow)
python3 scripts/benchmark.py robustness cartpole    # about 2 minutes
python3 scripts/benchmark.py robustness acrobot
python3 scripts/benchmark.py balance acrobot        # about a minute
python3 scripts/plot.py
```

Results are written to `results/`, the figure to `docs/`.

## Tests

16 tests: energy kept without force or friction, friction removing energy, upright as a balance point, the cart's
first response to a push; complex-step Jacobians against finite differences and second derivatives against a
finite-difference Hessian; the box QP against brute force and refusing a non-convex problem; iLQR's first step
equal to the Riccati solution on a linear problem; a limited-torque pendulum swing-up with iLQR and DDP, with cost
falling at every iteration; collocation agreeing with iLQR; Hermite-Simpson more accurate than the trapezoid rule;
LQR balancing; angle wrapping; the guided first rollout; feedback correcting a lighter pendulum where open loop
cannot.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE).
