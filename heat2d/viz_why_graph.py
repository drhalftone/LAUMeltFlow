"""When does a mesh actually require a graph network?

Three finite-volume meshes. Cells are nodes, shared faces are edges. Only the
third has no convolutional equivalent.

    python heat2d/viz_why_graph.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from scipy.spatial import Delaunay

E_C, N_C = "#2563eb", "#1e293b"
RED = dict(boxstyle="round", fc="#fef2f2", ec="#fca5a5")
GRN = dict(boxstyle="round", fc="#ecfdf5", ec="#6ee7b7")


def structured(xs, ys):
    cx, cy = .5 * (xs[:-1] + xs[1:]), .5 * (ys[:-1] + ys[1:])
    cen = np.stack(np.meshgrid(cx, cy, indexing="ij"), -1)
    quads = [[(xs[i], ys[j]), (xs[i + 1], ys[j]),
              (xs[i + 1], ys[j + 1]), (xs[i], ys[j + 1])]
             for i in range(len(cx)) for j in range(len(cy))]
    seg = [[cen[i, j], cen[i + 1, j]] for i in range(len(cx) - 1) for j in range(len(cy))]
    seg += [[cen[i, j], cen[i, j + 1]] for i in range(len(cx)) for j in range(len(cy) - 1)]
    return cen.reshape(-1, 2), np.array(quads), np.array(seg)


def draw(ax, cen, cells, seg, head, sub, verdict, style):
    ax.add_collection(PolyCollection(cells, facecolors="#f8fafc",
                                     edgecolors="#cbd5e1", linewidths=1))
    ax.add_collection(LineCollection(seg, colors=E_C, linewidths=1.7, zorder=3))
    ax.plot(cen[:, 0], cen[:, 1], "o", ms=5, color=N_C, zorder=4)
    ax.set_title(head, fontsize=12, pad=9)
    ax.text(.5, -.04, sub, transform=ax.transAxes, ha="center", va="top",
            fontsize=9.5, color="#475569")
    ax.text(.5, -.17, verdict, transform=ax.transAxes, ha="center", va="top",
            fontsize=9.5, bbox=style)
    ax.set_aspect("equal"); ax.axis("off")


def main():
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 6.6), constrained_layout=True)
    n = 7
    u = np.linspace(0, 1, n + 1)

    draw(ax[0], *structured(u, u),
         head="1.  Uniform structured",
         sub="the 1D heat-shield case\nevery cell is addressed by (i, j)",
         verdict="Every edge is identical, so the spacing is a\n"
                 "constant the network cannot learn anything from.\n"
                 "A CNN is EXACTLY equivalent.", style=RED)

    s = np.linspace(0, 1, n + 1) ** 2.6
    t = 1 - (1 - np.linspace(0, 1, n + 1)) ** 2.4
    draw(ax[1], *structured(s, t),
         head="2.  Stretched structured",
         sub="the KRUPS 2D case\nstill addressed by (i, j)",
         verdict="Lengths and face areas vary, so edge features\n"
                 "finally carry information. But it is still a lattice:\n"
                 "a CNN STILL WORKS, given the geometry as channels.",
         style=RED)

    rng = np.random.default_rng(3)
    pts = np.vstack([rng.random((46, 2)),
                     [[x, y] for x in (0, 1) for y in (0, 1)]])
    tri = Delaunay(pts)
    cells = pts[tri.simplices]
    cen = cells.mean(axis=1)
    seg = np.array([[cen[i], cen[k]] for i, nb in enumerate(tri.neighbors)
                    for k in nb if k > i])
    draw(ax[2], cen, cells, seg,
         head="3.  Unstructured",
         sub="not available in this project\nthere is no (i, j) at all",
         verdict="Neighbours sit in arbitrary directions and cells\n"
                 "have no grid position, so no kernel can be slid.\n"
                 "A CNN HAS NO ANALOGUE. This is the real argument.",
         style=GRN)

    fig.suptitle("Irregular GEOMETRY is not the argument for a graph network.  "
                 "Irregular CONNECTIVITY is.", fontsize=13.5, y=1.07)
    os.makedirs("heat2d/figs", exist_ok=True)
    p = "heat2d/figs/why_graph.png"
    fig.savefig(p, dpi=140, bbox_inches="tight")
    print("wrote", p)


if __name__ == "__main__":
    main()
