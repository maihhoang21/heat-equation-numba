"""Four solvers for the 1D heat equation (explicit finite differences).

All four compute exactly the same thing; they differ only in how the loops run:
  1. pure Python nested loops
  2. NumPy vectorization (inner loop replaced by array slicing)
  3. Numba JIT (the Python loops compiled to machine code)
  4. Numba JIT with a parallel inner loop (prange)
"""
import numpy as np
from numba import njit, prange


def make_grid(length, dx, dt, total_time, temp_left, temp_right):
    n_x = int(round(length / dx)) + 1          # include both ends of the rod
    n_t = int(round(total_time / dt)) + 1
    x = np.linspace(0, length, n_x)
    t = np.linspace(0, total_time, n_t)
    u = np.zeros((n_t, n_x))
    u[:, 0] = temp_left
    u[:, -1] = temp_right
    return u, x, t


def solve_python(u, r):
    """r = k * dt / dx**2"""
    n_t, n_x = u.shape
    for t in range(n_t - 1):
        for i in range(1, n_x - 1):
            u[t + 1, i] = u[t, i] + r * (u[t, i + 1] - 2 * u[t, i] + u[t, i - 1])
    return u


def solve_numpy(u, r):
    for t in range(u.shape[0] - 1):
        u[t + 1, 1:-1] = u[t, 1:-1] + r * (u[t, 2:] - 2 * u[t, 1:-1] + u[t, :-2])
    return u


@njit(cache=True)
def solve_numba(u, r):
    n_t, n_x = u.shape
    for t in range(n_t - 1):
        for i in range(1, n_x - 1):
            u[t + 1, i] = u[t, i] + r * (u[t, i + 1] - 2 * u[t, i] + u[t, i - 1])
    return u


@njit(parallel=True, cache=True)
def solve_numba_parallel(u, r):
    # Time steps depend on each other, so only the inner (space) loop can be split
    # across threads. Threads are started and joined once per time step.
    n_t, n_x = u.shape
    for t in range(n_t - 1):
        for i in prange(1, n_x - 1):
            u[t + 1, i] = u[t, i] + r * (u[t, i + 1] - 2 * u[t, i] + u[t, i - 1])
    return u


SOLVERS = {
    "Pure Python": solve_python,
    "NumPy vectorized": solve_numpy,
    "Numba JIT": solve_numba,
    "Numba parallel": solve_numba_parallel,
}
