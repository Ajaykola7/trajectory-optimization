import itertools
import unittest
import warnings

import numpy as np

from trajopt import collocation, derivatives, ilqr, mpc, systems

CART, ACROBOT, PENDULUM = systems.CartPole(), systems.Acrobot(), systems.Pendulum()


class Models(unittest.TestCase):
    def test_energy_is_kept_without_force_or_friction(self):
        for system in (CART, ACROBOT, PENDULUM):
            x0 = np.random.default_rng(0).normal(size=system.states)
            xs = systems.rollout(system, x0, np.zeros((2000, 1)), 0.001)
            energy = [system.energy(x) for x in xs]
            self.assertLess(max(energy) - min(energy), 1e-9, type(system).__name__)

    def test_friction_takes_energy_out(self):
        system = systems.Acrobot(friction=0.1)
        xs = systems.rollout(system, np.array([1.0, -0.5, 0.0, 0.0]), np.zeros((3000, 1)), 0.001)
        self.assertTrue(np.all(np.diff([system.energy(x) for x in xs]) <= 1e-12))

    def test_upright_is_a_balance_point(self):
        for system in (CART, ACROBOT, PENDULUM):
            np.testing.assert_allclose(system(system.goal, np.zeros(1)), 0, atol=1e-12)

    def test_cart_pushed_from_rest(self):
        """Hanging still, the pole is free to pivot, so in the first instant a push only moves the cart's own mass
        (F / cart mass), and the pole starts to swing back."""
        a = CART(np.zeros(4), np.array([2.6]))
        self.assertAlmostEqual(a[2], 2.6 / CART.cart_mass, places=9)
        self.assertLess(a[3], 0)


class Derivatives(unittest.TestCase):
    def test_complex_step_matches_finite_differences(self):
        for system in (CART, ACROBOT, PENDULUM):
            x, u = np.random.default_rng(1).normal(size=system.states), np.array([0.7])
            A, B = derivatives.step_jacobians(system, 0.05, x, u, systems.rk4)
            h = 1e-6
            for j, e in enumerate(np.eye(system.states)):
                np.testing.assert_allclose(A[:, j], (systems.rk4(system, x + h * e, u, 0.05) - systems.rk4(system, x - h * e, u, 0.05)) / (2 * h), atol=1e-7)
            np.testing.assert_allclose(B[:, 0], (systems.rk4(system, x, u + h, 0.05) - systems.rk4(system, x, u - h, 0.05)) / (2 * h), atol=1e-7)

    def test_hessians_are_symmetric_and_right(self):
        x, u = np.array([0.4, 0.3]), np.array([0.5])
        H = derivatives.step_hessians(PENDULUM, 0.05, x, u, systems.rk4)
        np.testing.assert_allclose(H, H.transpose(0, 2, 1))
        f = lambda z: systems.rk4(PENDULUM, z[:2], z[2:], 0.05)[1]                          # noqa: E731
        z, h = np.concatenate([x, u]), 1e-4
        numeric = np.array([[(f(z + h * a + h * b) - f(z + h * a - h * b) - f(z - h * a + h * b) + f(z - h * a - h * b)) / (4 * h * h)
                             for b in np.eye(3)] for a in np.eye(3)])
        np.testing.assert_allclose(H[1], numeric, atol=1e-5)


class BoxQP(unittest.TestCase):
    def test_against_brute_force(self):
        rng = np.random.default_rng(2)
        for _ in range(30):
            M = rng.normal(size=(3, 3))
            H, g = M @ M.T + 0.1 * np.eye(3), rng.normal(size=3) * 3
            lower, upper = -np.ones(3), np.ones(3)
            x, free, _ = ilqr.box_qp(H, g, lower, upper, np.zeros(3))
            value = lambda z: 0.5 * z @ H @ z + g @ z                                         # noqa: E731
            grid = np.array(list(itertools.product(np.linspace(-1, 1, 41), repeat=3)))
            self.assertLessEqual(value(x), min(value(z) for z in grid) + 1e-9)
            self.assertTrue(np.all(x >= lower) and np.all(x <= upper))
            np.testing.assert_array_equal(free, (x > lower + 1e-9) & (x < upper - 1e-9))

    def test_refuses_a_non_convex_problem(self):
        self.assertIsNone(ilqr.box_qp(np.array([[-1.0]]), np.array([0.5]), -np.ones(1), np.ones(1), np.zeros(1))[0])


class Optimisers(unittest.TestCase):
    def test_linear_quadratic_problem_is_solved_in_one_step(self):
        """For linear dynamics and quadratic cost, iLQR's first step is the Riccati solution (up to the solver's small
        starting regularisation)."""
        class Double:
            states, inputs, limit = 2, 1, 1e6

            def __call__(self, x, u):
                return np.array([x[1], u[0]])
        system, dt = Double(), 0.1
        cost = ilqr.Cost(np.eye(2), np.eye(1), 10 * np.eye(2), np.zeros(2))
        result = ilqr.solve(system, cost, np.array([1.0, 0.0]), np.zeros((30, 1)), dt, iterations=1)
        A, B = derivatives.step_jacobians(system, dt, np.zeros(2), np.zeros(1), systems.rk4)
        P, x, best = cost.Qf, np.array([1.0, 0.0]), []
        gains = []
        for _ in range(30):                                                                  # backward Riccati recursion
            K = np.linalg.solve(dt * cost.R + B.T @ P @ B, B.T @ P @ A)
            gains.append(K)
            P = dt * cost.Q + A.T @ P @ (A - B @ K)
        for K in reversed(gains):
            best.append(-K @ x)
            x = A @ x + B @ best[-1]
        np.testing.assert_allclose(result.controls, np.array(best), atol=1e-6)
        self.assertAlmostEqual(result.cost, cost.total(systems.rollout(system, [1.0, 0.0], np.array(best), dt), np.array(best), dt), places=9)

    def test_pendulum_swing_up_with_limits(self):
        """3 N m cannot lift the pendulum directly (it needs 9.8): it has to swing, in 4 s."""
        cost = ilqr.Cost(np.diag([0.1, 0.01]), 0.01 * np.eye(1), np.diag([100.0, 10.0]), PENDULUM.goal)
        for second in (False, True):
            result = ilqr.solve(PENDULUM, cost, np.zeros(2), np.zeros((80, 1)), 0.05, second_order=second)
            self.assertLess(np.abs(result.states[-1] - PENDULUM.goal).max(), 0.05)
            self.assertLessEqual(np.abs(result.controls).max(), PENDULUM.limit + 1e-12)
            self.assertAlmostEqual(np.abs(result.controls).max(), PENDULUM.limit)                  # it does use the full torque
            costs = [c for _, c, _ in result.history]
            self.assertTrue(np.all(np.diff(costs) < 0))

    def test_collocation_agrees_with_ilqr(self):
        cost = ilqr.Cost(np.diag([0.1, 0.01]), 0.01 * np.eye(1), np.diag([100.0, 10.0]), PENDULUM.goal)
        shooting = ilqr.solve(PENDULUM, cost, np.zeros(2), np.zeros((40, 1)), 0.075)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for method in ("trapezoid", "hermite-simpson"):
                plan = collocation.solve(PENDULUM, cost, np.zeros(2), 40, 0.075, method)
                self.assertTrue(plan.success, method)
                self.assertLess(abs(plan.cost - shooting.cost) / shooting.cost, 0.15, method)
                self.assertLessEqual(np.abs(plan.controls).max(), PENDULUM.limit + 1e-9)

    def test_hermite_simpson_is_more_accurate(self):
        """Each rule's segments, integrated finely with the rule's own control, against the next knot."""
        cost = ilqr.Cost(np.diag([0.1, 0.01]), 0.01 * np.eye(1), np.diag([100.0, 10.0]), PENDULUM.goal)
        errors = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for method in ("trapezoid", "hermite-simpson"):
                plan = collocation.solve(PENDULUM, cost, np.zeros(2), 40, 0.075, method)
                worst = 0.0
                for k in range(40):
                    x = plan.states[k]
                    for i in range(50):
                        x = systems.rk4(PENDULUM, x, plan.control_at(k * 0.075 + (i + 0.5) * 0.075 / 50), 0.075 / 50)
                    worst = max(worst, np.abs(x - plan.states[k + 1]).max())
                errors[method] = worst
        self.assertLess(errors["hermite-simpson"], 0.2 * errors["trapezoid"])


class Feedback(unittest.TestCase):
    def test_lqr_balances_the_cart_pole(self):
        K = mpc.balancer(CART, 0.005)
        x = CART.goal + np.array([0.1, 0.1, 0.0, 0.0])
        for _ in range(2000):                                                                  # 10 s
            x = systems.rk4(CART, x, np.clip(-K @ mpc.angle_error(CART, x), -CART.limit, CART.limit), 0.005)
        np.testing.assert_allclose(mpc.angle_error(CART, x), 0, atol=1e-4)

    def test_guided_first_rollout(self):
        """From a nudged start, playing the old controls blind lets the cart-pole fall; following the old feedback
        keeps the first rollout near the plan, which is what the optimiser then improves on."""
        cost = ilqr.Cost(np.diag([0.1, 0.1, 0.01, 0.01]), 0.01 * np.eye(1), np.diag([100.0, 100.0, 10.0, 10.0]), CART.goal)
        plan = ilqr.solve(CART, cost, np.zeros(4), np.zeros((80, 1)), 0.05, iterations=300)
        gains = ilqr.feedback(CART, cost, plan.states, plan.controls, 0.05)
        start = plan.states[50] + np.array([0.0, 0.05, 0.0, 0.1])
        blind = ilqr.solve(CART, cost, start, plan.controls[50:], 0.05, iterations=0)
        guided = ilqr.solve(CART, cost, start, plan.controls[50:], 0.05, iterations=0, guide=(plan.states[50:], gains[50:]))
        self.assertGreater(np.abs(mpc.angle_error(CART, blind.states[-1])).max(), 1.0)
        self.assertLess(np.abs(mpc.angle_error(CART, guided.states[-1])).max(), 0.1)
        # The controller itself starts each answer that way: with no optimiser iterations its control is the plan's
        # control plus the plan's feedback on the error, not the plan's control alone.
        policy = mpc.TrackingMPC(CART, cost, plan, 0.05, iterations=0)
        expected = np.clip(plan.controls[50] + gains[50] @ (start - plan.states[50]), -CART.limit, CART.limit)
        np.testing.assert_allclose(policy(50, start), expected, atol=1e-9)
        self.assertGreater(np.abs(expected - plan.controls[50]).max(), 0.1)
        np.testing.assert_allclose(mpc.TrackingMPC(CART, cost, plan, 0.05, iterations=0, guided=False)(50, start), plan.controls[50], atol=1e-12)

    def test_angles_wrap(self):
        np.testing.assert_allclose(mpc.angle_error(ACROBOT, ACROBOT.goal + [2 * np.pi, -2 * np.pi, 0.1, 0]), [0, 0, 0.1, 0], atol=1e-12)
        np.testing.assert_allclose(mpc.angle_error(CART, CART.goal + [3.0, 2 * np.pi, 0, 0]), [3.0, 0, 0, 0], atol=1e-12)

    def test_feedback_corrects_a_lighter_pendulum(self):
        cost = ilqr.Cost(np.diag([0.1, 0.01]), 0.01 * np.eye(1), np.diag([100.0, 10.0]), PENDULUM.goal)
        plan = ilqr.solve(PENDULUM, cost, np.zeros(2), np.zeros((80, 1)), 0.05)
        gains = ilqr.feedback(PENDULUM, cost, plan.states, plan.controls, 0.05)
        for policy in (mpc.OpenLoop(plan), mpc.TimeVaryingLQR(plan, gains), mpc.TrackingMPC(PENDULUM, cost, plan, 0.05)):
            self.assertTrue(mpc.execute(PENDULUM, PENDULUM, policy, np.zeros(2), 80, 0.05)[0], type(policy).__name__)
        # 5% lighter: the motor has room to correct, and feedback uses it; playing the plan blind misses the top.
        lighter = systems.Pendulum(mass=0.95)
        for policy in (mpc.TimeVaryingLQR(plan, gains), mpc.TrackingMPC(PENDULUM, cost, plan, 0.05)):
            self.assertTrue(mpc.execute(lighter, PENDULUM, policy, np.zeros(2), 80, 0.05)[0], type(policy).__name__)
        self.assertFalse(mpc.execute(lighter, PENDULUM, mpc.OpenLoop(plan), np.zeros(2), 80, 0.05)[0])


if __name__ == "__main__":
    unittest.main()
