"""Martin's own four-panel KRUPS summary, redrawn in matplotlib.

    python heat2d/viz_krups_summary.py

Reproduces kitten_core/cases/KRUPS/plot.gnu, which needs gnuplot. Same data,
same panels: initial mesh, nose probe temperatures, surface temperatures at
three stations, and surface recession. Dashed grey is the archived full-KITTEN2
reference, which is a solver comparison and not experimental data.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CASE = "kitten_core/cases/KRUPS"
STATIONS = [(1, "Nose"), (45, "Mid-surface"), (90, "Aft pole")]


def csv(path):
    return np.genfromtxt(path, delimiter=",", comments="#")


def contour(path):
    a = np.genfromtxt(path, skip_header=2)
    a = a[a[:, 0] >= 0]
    return a[:, 0] * 1e3, a[:, 1] * 1e3


def main():
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9), constrained_layout=True)

    # 1. initial mesh and contours
    a = ax[0, 0]
    m = np.genfromtxt(f"{CASE}/preparation/mesh/mesh_edges.dat", comments="#")
    a.plot(m[:, 0] * 1e3, m[:, 1] * 1e3, color="#b8c3cc", lw=0.4)
    a.plot(*contour(f"{CASE}/outer.dat"), lw=2, color="#183b56", label="Outer surface")
    a.plot(*contour(f"{CASE}/inner.dat"), lw=2, color="#d97706", label="Inner surface")
    a.set(xlabel="Radius [mm]", ylabel="Axial coordinate [mm]",
          title="Initial mesh and contours (axisymmetric meridian)")
    a.set_aspect("equal"); a.legend(fontsize=8)

    # 2. nose probes at fixed initial depths
    a = ax[0, 1]
    p, pr = csv(f"{CASE}/results/probes.csv"), csv(f"{CASE}/reference/probes.csv")
    for k, lab in enumerate(["1 mm", "12 mm", "24.4 mm"], start=1):
        y = np.where(p[:, k] > 0, p[:, k], np.nan)
        a.plot(p[:, 0], y, lw=2, label=lab)
        yr = np.where(pr[:, k] > 0, pr[:, k], np.nan)
        a.plot(pr[:, 0], yr, ls="--", lw=1, color="#999999",
               label="Historical full solver" if k == 1 else None)
    a.set(xlabel="Time [s]", ylabel="Temperature [K]",
          title="Nose temperatures at fixed initial positions")
    a.legend(fontsize=8)

    # 3. wall temperature at three stations
    a = ax[1, 0]
    h, hr = csv(f"{CASE}/results/aeroheating.csv"), csv(f"{CASE}/reference/aeroheating.csv")
    for j, lab in STATIONS:
        s = h[h[:, 2] == j]
        a.plot(s[:, 0], s[:, 3], lw=2, label=lab)
    for i, (j, _) in enumerate(STATIONS[:2]):
        s = hr[hr[:, 2] == j]
        y = np.where(s[:, 3] > 0, s[:, 3], np.nan)
        a.plot(s[:, 0], y, ls="--", lw=1, color="#999999",
               label="Historical full solver" if i == 0 else None)
    a.set(xlabel="Time [s]", ylabel="Wall temperature [K]",
          title="Surface temperatures (nose, shoulder, aft pole)")
    a.legend(fontsize=8)

    # 4. recession
    a = ax[1, 1]
    r, rr = csv(f"{CASE}/results/recession.csv"), csv(f"{CASE}/reference/recession.csv")
    for j, lab in STATIONS:
        s = r[r[:, 1] == j]
        a.plot(s[:, 0], s[:, 4] * 1e3, lw=2, label=lab)
    s = rr[rr[:, 1] == 1]
    a.plot(s[:, 0], s[:, 4] * 1e3, ls="--", lw=1, color="#999999",
           label="Historical full solver")
    a.set(xlabel="Time [s]", ylabel="Displacement [mm]",
          title="Surface displacement from initial OML")
    a.legend(fontsize=8)

    fig.suptitle("KITTEN Core: KRUPS / KREPE-2, TACOT, 25.4 mm shell", fontsize=12)
    os.makedirs("heat2d/figs", exist_ok=True)
    out = "heat2d/figs/krups_summary.png"
    fig.savefig(out, dpi=130)
    print("wrote", out)
    print(f"  peak nose wall T  {h[h[:,2]==1][:,3].max():.0f} K")
    print(f"  max recession     {r[:,4].max()*1e3:.2f} mm")


if __name__ == "__main__":
    main()
