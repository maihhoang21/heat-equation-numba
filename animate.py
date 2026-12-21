"""Make an animated GIF of heat spreading into the rod from both hot ends."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from solvers import make_grid, solve_numba

LENGTH, K, DX, DT, TOTAL = 10.0, 0.466, 0.1, 0.0001, 10.0
u, x, t = make_grid(LENGTH, DX, DT, TOTAL, 200.0, 200.0)
u = solve_numba(u, K * DT / DX**2)

frames = np.unique(np.concatenate([[0], np.geomspace(1, len(t) - 1, 70).astype(int)]))
fig, (ax_rod, ax_line) = plt.subplots(2, 1, figsize=(7, 4.2), gridspec_kw={"height_ratios": [1, 3]})
img = ax_rod.imshow(u[:1], aspect="auto", cmap="inferno", vmin=0, vmax=200, extent=[0, LENGTH, 0, 1])
ax_rod.set_yticks([]); ax_rod.set_xticks([]); ax_rod.set_title("Metal rod, both ends held at 200 °C")
(line,) = ax_line.plot(x, u[0], color="#d1495b", lw=2.5)
ax_line.set_xlim(0, LENGTH); ax_line.set_ylim(-5, 210)
ax_line.set_xlabel("Position along rod (m)"); ax_line.set_ylabel("Temperature (°C)")
label = ax_line.text(0.5, 0.9, "", transform=ax_line.transAxes, ha="center", fontsize=11)
for s in ("top", "right"):
    ax_line.spines[s].set_visible(False)
plt.tight_layout()

def draw(i):
    img.set_data(u[i:i + 1]); line.set_ydata(u[i]); label.set_text(f"t = {t[i]:.2f} s")
    return img, line, label

anim = FuncAnimation(fig, draw, frames=frames, blit=False)
anim.save("images/heat_spreading.gif", writer=PillowWriter(fps=12), dpi=90)
print("Saved images/heat_spreading.gif")
