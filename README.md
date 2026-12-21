# Speeding Up a Physics Simulation 339× with Numba

![Heat spreading into a metal rod from both ends](images/heat_spreading.gif)

**Question:** how much faster can a plain-Python numerical simulation get without rewriting it in another language, and does running it on more CPU threads always help?

**Answer:** compiling the loops with Numba made it **339× faster** with one decorator. Running the same loop on multiple threads made it **85× slower** than the single-threaded Numba version.

## The simulation

A 10 m metal rod starts at 0 °C, with both ends held at 200 °C. The 1D heat equation is solved with explicit finite differences for 10 simulated seconds (100,000 time steps). The stability condition `k·dt/dx² ≤ 0.5` is checked before running (here it is 0.0047).

## Four versions of the same solver

| Version | What changes |
|---|---|
| Pure Python | Two nested `for` loops (time, then space) |
| NumPy vectorized | Inner space loop replaced by array slicing |
| Numba JIT | Same nested loops as pure Python, plus `@njit` |
| Numba parallel | Inner loop split across threads with `prange` |

`benchmark.py` checks that all four produce the same temperatures before reporting times.

## Results

![Runtime comparison](images/runtime_comparison.png)

| Version | Runtime | Speedup |
|---|---|---|
| Pure Python | 5.14 s | 1× |
| NumPy vectorized | 0.30 s | 17× |
| **Numba JIT** | **0.015 s** | **339×** |
| Numba parallel | 1.30 s | 4× |

*Average of 3 runs after one warm-up run (so Numba's compile time is not counted), measured on a laptop. Exact numbers vary by machine.*

## Why parallel was slower

Each time step depends on the previous one, so only the inner loop over the 100 grid points can be split across threads. That means threads are started and synchronized **100,000 times**, each time for only about 100 multiply-adds of work. The coordination costs far more than the arithmetic it saves.

Takeaway: parallelism pays off when each task is large compared with the cost of coordinating threads. For a small grid, a single compiled loop wins. You can test larger grids with:

```bash
python benchmark.py --dx 0.01 --dt 0.000001 --total-time 0.1 --skip-python
```

## Run it

```bash
pip install -r requirements.txt
python benchmark.py   # timings, correctness check, and images/runtime_comparison.png
python animate.py     # images/heat_spreading.gif
```

## Files

- `solvers.py`: the four solvers and grid setup
- `benchmark.py`: timing, correctness check, chart
- `animate.py`: the animation at the top of this page
