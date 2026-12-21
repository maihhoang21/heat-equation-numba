"""Time each solver, check they agree, and save a bar chart.

Usage: python benchmark.py            (rod: 10 m, dx 0.1 m, dt 0.0001 s, 10 s simulated)
       python benchmark.py --dx 0.01 --dt 0.000001 --total-time 0.1 --skip-python
           (10x more grid points: see whether parallel starts to pay off)
"""
import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from solvers import SOLVERS, make_grid

def plot_results(results, base, n_steps, n_points, path="images/runtime_comparison.png"):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = list(results)
    bars = ax.bar(names, [results[n] for n in names], color=["#9aa5b1", "#5b8def", "#1f9d6b", "#e0883e"][: len(names)])
    ax.set_yscale("log")
    ax.set_ylabel("Runtime (seconds, log scale)")
    ax.set_title(f"1D heat equation: {n_steps:,} time steps x {n_points} grid points")
    for b, n in zip(bars, names):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.15,
                f"{results[n]:.3f}s\n{base / results[n]:.0f}x", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(top=max(results.values()) * 6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"Saved {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--length", type=float, default=10.0)
    p.add_argument("--k", type=float, default=0.466)
    p.add_argument("--dx", type=float, default=0.1)
    p.add_argument("--dt", type=float, default=0.0001)
    p.add_argument("--total-time", type=float, default=10.0)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--skip-python", action="store_true", help="skip the slow pure-Python solver")
    args = p.parse_args()

    r = args.k * args.dt / args.dx**2
    print(f"Stability ratio k*dt/dx^2 = {r:.4f} ({'stable' if r <= 0.5 else 'UNSTABLE'})")

    results, outputs = {}, {}
    for name, solver in SOLVERS.items():
        if name == "Pure Python" and args.skip_python:
            continue
        u, x, t = make_grid(args.length, args.dx, args.dt, args.total_time, 200.0, 200.0)
        solver(u.copy(), r)                       # warm-up (includes Numba compile time)
        times = []
        for _ in range(args.runs):
            u0 = u.copy()
            start = time.perf_counter()
            out = solver(u0, r)
            times.append(time.perf_counter() - start)
        results[name] = float(np.mean(times))
        outputs[name] = out[-1]
        print(f"{name:<18} {results[name]:9.4f} s")

    ref = next(iter(outputs.values()))
    for name, final in outputs.items():
        assert np.allclose(final, ref), f"{name} disagrees with the others"
    print("All solvers give the same answer.")

    base = results.get("Pure Python", max(results.values()))
    print(f"\n{'Method':<18}{'Time (s)':>10}{'Speedup':>10}")
    for name, sec in results.items():
        print(f"{name:<18}{sec:>10.4f}{base / sec:>9.1f}x")

    plot_results(results, base, len(t) - 1, len(x))
