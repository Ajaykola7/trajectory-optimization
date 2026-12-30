"""The figure in the README (after the benchmarks have run).

    python3 scripts/plot.py
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark import DT, problem  # noqa: E402
from trajopt import ilqr  # noqa: E402


def draw_cartpole(axis, states, system):
    for k, x in enumerate(states[::4]):
        shade = 0.25 + 0.75 * k / max(1, len(states[::4]) - 1)
        tip = np.array([x[0] + system.length * np.sin(x[1]), -system.length * np.cos(x[1])])      # the pole's mass sits at its tip
        axis.plot([x[0], tip[0]], [0, tip[1]], color=plt.cm.Blues(shade), lw=2)
        axis.plot(*tip, "o", color=plt.cm.Blues(shade), ms=5)
        axis.add_patch(plt.Rectangle((x[0] - 0.06, -0.03), 0.12, 0.06, color=plt.cm.Greys(shade), zorder=3))
    axis.axhline(0, color="black", lw=0.6)
    axis.set_aspect("equal")
    axis.set_title("Cart-pole swing-up (iLQR), every 0.2 s")
    axis.set_xlabel("m")


def draw_acrobot(axis, states, system):
    for k, x in enumerate(states[::5]):
        shade = 0.25 + 0.75 * k / max(1, len(states[::5]) - 1)
        elbow = system.l1 * np.array([np.sin(x[0]), -np.cos(x[0])])
        hand = elbow + 2 * system.lc2 * np.array([np.sin(x[0] + x[1]), -np.cos(x[0] + x[1])])
        axis.plot([0, elbow[0], hand[0]], [0, elbow[1], hand[1]], color=plt.cm.Oranges(shade), lw=2)
    axis.plot(0, 0, "ko", ms=4)
    axis.set_aspect("equal")
    axis.set_title("Acrobot swing-up (iLQR), every 0.25 s")
    axis.set_xlabel("m")


def main():
    figure = plt.figure(figsize=(18, 8.5))
    grid = figure.add_gridspec(2, 3)
    for column, (name, draw) in enumerate((("cartpole", draw_cartpole), ("acrobot", draw_acrobot))):
        system, cost, steps = problem(name)
        plan = ilqr.solve(system, cost, np.zeros(4), np.zeros((steps, 1)), DT, iterations=500)
        draw(figure.add_subplot(grid[0, column]), plan.states, system)
    curves = figure.add_subplot(grid[0, 2])
    for name, style in (("cartpole", "-"), ("acrobot", "--")):
        result = json.loads((ROOT / f"results/solvers_{name}.json").read_text())
        best = min(result[m]["cost"] for m in ("iLQR", "DDP"))
        for method, colour in (("iLQR", "#1a73e8"), ("DDP", "#d93025")):
            history = np.array(result[method]["history"])
            curves.semilogy(history[:, 0], np.maximum(history[:, 1] - best, 1e-9), style, color=colour, label=f"{method}, {name}")
    curves.set_xlabel("iteration")
    curves.set_ylabel("cost above the best found")
    curves.set_title("Convergence")
    curves.legend(fontsize=8)
    curves.grid(alpha=0.3, which="both")
    bars = figure.add_subplot(grid[1, :])
    names = None
    for k, (name, colour) in enumerate((("cartpole", "#1a73e8"), ("acrobot", "#e8710a"))):
        result = json.loads((ROOT / f"results/robustness_{name}.json").read_text())
        names = list(result)
        x = np.arange(len(names)) + (k - 0.5) * 0.38
        bars.bar(x, [100 * result[n]["success"] for n in names], 0.38, color=colour, label={"cartpole": "Cart-pole", "acrobot": "Acrobot"}[name])
        for xi, n in zip(x, names):
            bars.text(xi, 100 * result[n]["success"] + 1.5, f"{100 * result[n]['success']:.0f}%", ha="center", fontsize=8)
    bars.set_xticks(range(len(names)), [n.replace(", plan", ",\nplan").replace(", 2 s", ",\n2 s").replace(", first", ",\nfirst") for n in names], fontsize=8.5)
    bars.set_ylabel("swung up and balanced (%)")
    bars.set_ylim(0, 115)
    bars.set_title("30 runs each on systems unlike the model (masses off by up to 20%, acrobot 10%; unmodelled friction; sensor noise)")
    bars.legend(loc="upper left")
    figure.tight_layout()
    (ROOT / "docs").mkdir(exist_ok=True)
    figure.savefig(ROOT / "docs/overview.png", dpi=120, bbox_inches="tight", metadata={"Software": None})
    print("wrote docs/overview.png")


if __name__ == "__main__":
    main()
