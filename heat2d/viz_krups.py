"""Temperature field on the KRUPS mesh at four times.

    python heat2d/viz_krups.py

Reads the snapshot files KITTEN Core writes. Each snapshot holds one block of
four corner rows per cell, blank-line separated, with the cell's state repeated
on every corner.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

RES = "kitten_core/cases/KRUPS/results"
COLS = "x y T p rho_s char gas_flux vx vy speed".split()


def read_snapshot(path):
    """Return (time, corners[ncell,4,2], values[ncell,8])."""
    with open(path) as f:
        time = float(f.readline().split(":")[1])
        f.readline()
        rows = [list(map(float, ln.split())) for ln in f if ln.strip()]
    a = np.asarray(rows).reshape(-1, 4, 10)
    return time, a[:, :, :2], a[:, 0, 2:]


def main():
    ids = [1, 20, 50, 100]
    snaps = [read_snapshot(f"{RES}/snapshot_{i:03d}.dat") for i in ids]
    tmax = max(v[:, 0].max() for _, _, v in snaps)

    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6), constrained_layout=True)
    for ax, (t, xy, val) in zip(axes, snaps):
        pc = PolyCollection(xy * 1e3, cmap="inferno", edgecolors="none")
        pc.set_array(val[:, 0])
        pc.set_clim(300, tmax)
        ax.add_collection(pc)
        ax.set_xlim((xy[:, :, 0].min() * 1e3) - 1, (xy[:, :, 0].max() * 1e3) + 1)
        ax.set_ylim(xy[:, :, 1].min() * 1e3 - 1, xy[:, :, 1].max() * 1e3 + 1)
        ax.set_aspect("equal")
        ax.set_title(f"t = {t:.0f} s      peak {val[:, 0].max():.0f} K", fontsize=10)
        ax.set_xlabel("radius [mm]")
    axes[0].set_ylabel("axial [mm]")
    fig.colorbar(pc, ax=axes, label="temperature [K]", shrink=0.85)
    fig.suptitle("KRUPS / KREPE-2 capsule, 25.4 mm TACOT, 40 x 90 axisymmetric mesh",
                 fontsize=11)
    out = "heat2d/figs/krups_temperature.png"
    import os
    os.makedirs("heat2d/figs", exist_ok=True)
    fig.savefig(out, dpi=140)
    print("wrote", out)

    for t, xy, val in snaps:
        print(f"  t={t:7.1f}s  T {val[:,0].min():6.1f}-{val[:,0].max():7.1f} K"
              f"   char {val[:,3].min():.3f}-{val[:,3].max():.3f}"
              f"   cells {len(val)}")


if __name__ == "__main__":
    sys.exit(main())
