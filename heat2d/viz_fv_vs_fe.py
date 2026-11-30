"""Finite volume and finite element give different graphs on the same mesh.

    python heat2d/viz_fv_vs_fe.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

N = 5
FV_C, FE_C, X_C = "#2563eb", "#059669", "#b91c1c"
BOX = dict(boxstyle="round", fc="#f8fafc", ec="#cbd5e1")


def grid(ax):
    for k in range(N + 1):
        ax.plot([0, N], [k, k], color="#cbd5e1", lw=1, zorder=1)
        ax.plot([k, k], [0, N], color="#cbd5e1", lw=1, zorder=1)


def main():
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 7.2), constrained_layout=True)

    # ---------------- finite volume: unknowns at cell centres ---------------
    a = ax[0]
    grid(a)
    cc = np.array([[i + .5, j + .5] for j in range(N) for i in range(N)])
    a.plot(cc[:, 0], cc[:, 1], "o", ms=7, color="#334155", zorder=4)
    c = np.array([2.5, 2.5])
    a.add_patch(Rectangle((2, 2), 1, 1, color="#dbeafe", zorder=2))
    for d in ([1, 0], [-1, 0], [0, 1], [0, -1]):
        n = c + d
        a.annotate("", xy=n, xytext=c, zorder=5,
                   arrowprops=dict(arrowstyle="-", color=FV_C, lw=3.2))
        a.add_patch(Rectangle((n[0] - .5, n[1] - .5), 1, 1,
                              fc="none", ec=FV_C, lw=2, zorder=3))
    dg = c + np.array([1, 1])
    a.plot([c[0], dg[0]], [c[1], dg[1]], ls=(0, (3, 3)), color=X_C, lw=2, zorder=5)
    a.plot(*(c + [.5, .5]), "x", ms=16, mew=3.5, color=X_C, zorder=6)
    a.annotate("they share only a corner.\nzero face area, so no flux,\nso no edge",
               xy=(3.0, 3.0), xytext=(3.4, 6.05), color=X_C, fontsize=9.5,
               ha="center", arrowprops=dict(arrowstyle="->", color=X_C))
    a.plot(c[0], c[1], "o", ms=11, color="#1e3a8a", zorder=6)
    a.set_title("FINITE VOLUME\nunknown is the average inside each cell",
                fontsize=12, color=FV_C)
    a.text(.5, -.17, "cells are nodes  •  shared faces are edges  •  4 neighbours\n"
                     "what enters one cell left another, so it conserves exactly",
           transform=a.transAxes, ha="center", fontsize=10, bbox=BOX)

    # ---------------- finite element: unknowns at vertices ------------------
    a = ax[1]
    grid(a)
    vv = np.array([[i, j] for j in range(N + 1) for i in range(N + 1)])
    a.plot(vv[:, 0], vv[:, 1], "o", ms=7, color="#334155", zorder=4)
    c = np.array([3, 3])
    for dx, dy in [(-1, -1), (0, -1), (-1, 0), (0, 0)]:
        a.add_patch(Rectangle((c[0] + dx, c[1] + dy), 1, 1,
                              color="#d1fae5", zorder=2))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == dy == 0:
                continue
            n = c + np.array([dx, dy])
            diag = dx and dy
            a.annotate("", xy=n, xytext=c, zorder=5,
                       arrowprops=dict(arrowstyle="-", color=FE_C,
                                       lw=3.2, ls="--" if diag else "-"))
    a.annotate("the diagonal vertex IS connected.\nit sits on the same element,\n"
               "so the shape functions couple them",
               xy=(4, 4), xytext=(2.0, 6.05), color=FE_C, fontsize=9.5,
               ha="center", arrowprops=dict(arrowstyle="->", color=FE_C))
    a.plot(c[0], c[1], "o", ms=11, color="#065f46", zorder=6)
    a.set_title("FINITE ELEMENT\nunknown is the value at each mesh vertex",
                fontsize=12, color=FE_C)
    a.text(.5, -.17, "vertices are nodes  •  sharing an element is an edge  •  8 neighbours\n"
                     "the solution is a smooth fit, not a budget of what is inside a box",
           transform=a.transAxes, ha="center", fontsize=10, bbox=BOX)

    for a in ax:
        a.set_aspect("equal"); a.axis("off")
        a.set_xlim(-.45, N + .45); a.set_ylim(-.45, N + 1.95)

    fig.suptitle("Same mesh, two discretizations, two different graphs",
                 fontsize=13.5)
    os.makedirs("heat2d/figs", exist_ok=True)
    p = "heat2d/figs/fv_vs_fe_graph.png"
    fig.savefig(p, dpi=140, bbox_inches="tight")
    print("wrote", p)


if __name__ == "__main__":
    main()
