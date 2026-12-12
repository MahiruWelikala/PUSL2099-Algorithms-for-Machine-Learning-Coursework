"""Plot the paths of the five optimizers on two 2D test functions.

Run from the repo root:   python scripts/plot_optimizer_paths.py
Output:                   results/figures/optimizer_paths.png  (300 dpi)

Left panel : elongated quadratic f(x, y) = 0.5 * (x^2 + 25 y^2), minimum at (0, 0).
Right panel: Rosenbrock f(x, y) = (1 - x)^2 + 100 (y - x^2)^2,   minimum at (1, 1).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed; write straight to a file
import matplotlib.pyplot as plt
import numpy as np

# make `from src.optimizers import ...` work when started as `python scripts/...` from the repo root
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.optimizers import OPTIMIZER_NAMES, get_optimizer  # noqa: E402

# --------------------------------------------------------------------------- #
# Settings (fixed number of steps and a per-optimizer learning rate for each panel)
# --------------------------------------------------------------------------- #
QUAD_START = (4.0, 2.0)
QUAD_STEPS = 40
QUAD_LR = {"sgd": 0.05, "momentum": 0.01, "rmsprop": 0.05, "adagrad": 0.5, "adam": 0.1}

ROSEN_START = (-1.2, 1.0)
ROSEN_STEPS = 2000
ROSEN_LR = {"sgd": 1e-3, "momentum": 1e-3, "rmsprop": 3e-3, "adagrad": 0.1, "adam": 0.02}

# one consistent colour (and label) per optimizer
COLOR = {"sgd": "tab:blue", "momentum": "tab:orange", "rmsprop": "tab:green",
         "adagrad": "tab:red", "adam": "tab:purple"}
LABEL = {"sgd": "SGD", "momentum": "SGD + momentum", "rmsprop": "RMSprop",
         "adagrad": "AdaGrad", "adam": "Adam"}


# --------------------------------------------------------------------------- #
# Test functions
# --------------------------------------------------------------------------- #
def quad_loss(x, y):
    return 0.5 * (x ** 2 + 25.0 * y ** 2)


def quad_grad(p):
    return np.array([p[0], 25.0 * p[1]])


def rosen_loss(x, y):
    return (1.0 - x) ** 2 + 100.0 * (y - x ** 2) ** 2


def rosen_grad(p):
    x, y = p
    return np.array([-2.0 * (1.0 - x) - 400.0 * x * (y - x ** 2), 200.0 * (y - x ** 2)])


def trajectory(name, lr, grad, start, n_steps):
    """Run optimizer `name` for n_steps; return array of shape (n_steps + 1, 2)."""
    params = {"x": np.array(start, dtype=float)}
    opt = get_optimizer(name, params, lr)
    path = [params["x"].copy()]
    for _ in range(n_steps):
        opt.step(params, {"x": grad(params["x"])})
        path.append(params["x"].copy())
    return np.array(path)


def draw_panel(ax, loss, grad, start, minimum, lrs, n_steps, xlim, ylim, levels, title, marker_every):
    """Contours + the five trajectories + start/minimum markers on one axis."""
    gx, gy = np.meshgrid(np.linspace(*xlim, 400), np.linspace(*ylim, 400))
    ax.contour(gx, gy, loss(gx, gy), levels=levels, colors="0.75", linewidths=0.7)
    # line widths shrink with drawing order, so a later path does not completely hide an earlier one
    widths = {"sgd": 4.5, "momentum": 1.2, "rmsprop": 3.2, "adagrad": 2.2, "adam": 1.2}
    for name in OPTIMIZER_NAMES:
        path = trajectory(name, lrs[name], grad, start, n_steps)
        final = loss(*path[-1])
        ax.plot(path[:, 0], path[:, 1], "-", color=COLOR[name], lw=widths[name], alpha=0.85,
                label=f"{LABEL[name]} (lr={lrs[name]:g}, final f={final:.2g})")
        ax.plot(path[::marker_every, 0], path[::marker_every, 1], "o", color=COLOR[name], ms=3)
        # big X = where the optimizer is after its last step
        ax.plot(*path[-1], "X", color=COLOR[name], mec="black", mew=1.0, ms=11, zorder=5)
        print(f"  {title.split(',')[0]:<22s} {name:9s} lr={lrs[name]:<6g} final f = {final:.3e}  end = {np.round(path[-1], 4)}")
    ax.plot([], [], "X", color="white", mec="black", ms=9, label="X = position after the last step")
    ax.plot(*start, "ks", ms=8, label="start")
    ax.plot(*minimum, "k*", ms=14, label="minimum")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    ax.legend(fontsize=7.5, loc="best")


def main():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
    print("Final losses:")
    draw_panel(axes[0], quad_loss, quad_grad, QUAD_START, (0.0, 0.0), QUAD_LR, QUAD_STEPS,
               xlim=(-1.0, 4.6), ylim=(-2.4, 2.4), levels=[0.1, 0.5, 1, 2, 4, 8, 16, 32, 58],
               title=f"Elongated quadratic, {QUAD_STEPS} steps", marker_every=1)
    draw_panel(axes[1], rosen_loss, rosen_grad, ROSEN_START, (1.0, 1.0), ROSEN_LR, ROSEN_STEPS,
               xlim=(-1.6, 1.6), ylim=(-0.6, 2.2), levels=np.logspace(-1, 3, 13),
               title=f"Rosenbrock, {ROSEN_STEPS} steps", marker_every=200)
    fig.suptitle("Paths of the five hand-written optimizers (same start per panel)")
    fig.tight_layout()
    out = REPO_ROOT / "results" / "figures" / "optimizer_paths.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
