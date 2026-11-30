"""The KRUPS mesh as a graph: cells become nodes, shared faces become edges.

    python heat2d/viz_graph_2d.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Rectangle

CASE = "kitten_core/cases/KRUPS"
NJ, NI = 90, 40                      # stations along surface, cells through thickness
C_DEPTH, C_SURF = "#2563eb", "#059669"
C_NODE, C_GHOST = "#111827", "#b91c1c"
BOX = dict(boxstyle="round", fc="w", ec="#bbb", alpha=.95)

ZJ, ZI = slice(2, 7), slice(NI - 6, NI)   # the zoom window: 5 stations x 6 cells


def read(path):
    rows = [list(map(float, l.split())) for l in open(path)
            if l.strip() and not l.startswith("#")]
    a = np.asarray(rows).reshape(NJ, NI, 4, 10)
    return a[..., :2], a[:, :, 0, 2:]


def edges(c):
    depth = np.stack([c[:, :-1], c[:, 1:]], axis=2).reshape(-1, 2, 2)
    surf = np.stack([c[:-1, :], c[1:, :]], axis=2).reshape(-1, 2, 2)
    return depth, surf


def main():
    corners, _ = read(f"{CASE}/results/snapshot_001.dat")
    cen = corners.mean(axis=2)

    fig, ax = plt.subplots(1, 2, figsize=(14.5, 7.0),
                           gridspec_kw={"width_ratios": [1, 1.25]},
                           constrained_layout=True)

    # ---- left: the mesh, with the zoom window marked -----------------------
    a = ax[0]
    a.add_collection(PolyCollection(corners.reshape(-1, 4, 2) * 1e3,
                                    facecolors="#eef3f7", edgecolors="#c3ccd4",
                                    linewidths=.25))
    a.plot(cen[..., 0].ravel() * 1e3, cen[..., 1].ravel() * 1e3, ".",
           ms=.9, color=C_NODE)
    z = cen[ZJ, ZI].reshape(-1, 2) * 1e3
    pad = 4
    a.add_patch(Rectangle((z[:, 0].min() - pad, z[:, 1].min() - pad),
                          np.ptp(z[:, 0]) + 2 * pad, np.ptp(z[:, 1]) + 2 * pad,
                          fill=False, ec=C_GHOST, lw=1.8, zorder=6))
    a.annotate("zoom", xy=(z[:, 0].max() + pad, z[:, 1].mean()),
               xytext=(78, -92), color=C_GHOST, fontsize=11, ha="center",
               weight="bold",
               arrowprops=dict(arrowstyle="->", color=C_GHOST, lw=1.6))
    a.set_title(f"{NJ} stations x {NI} cells deep = {NJ*NI:,} nodes", fontsize=12)
    a.text(.46, .62, "node = one cell: T, pressure, solid density,\n"
                     "char fraction, gas flux, pore velocity\n"
                     "edge = a face shared by two cells",
           transform=a.transAxes, fontsize=9.5, bbox=BOX, va="center", ha="center")

    # ---- right: zoom showing the actual graph ------------------------------
    a = ax[1]
    cz = cen[ZJ, ZI]
    qz = corners[ZJ, ZI].reshape(-1, 4, 2)
    dz, sz = edges(cz)
    a.add_collection(PolyCollection(qz * 1e3, facecolors="#f7f9fb",
                                    edgecolors="#c3ccd4", linewidths=1.0))
    a.add_collection(LineCollection(dz * 1e3, colors=C_DEPTH, linewidths=2.4,
                                    label="edge through the thickness", zorder=4))
    a.add_collection(LineCollection(sz * 1e3, colors=C_SURF, linewidths=2.4,
                                    label="edge along the surface", zorder=4))
    a.plot(cz[..., 0].ravel() * 1e3, cz[..., 1].ravel() * 1e3, "o", ms=7,
           color=C_NODE, label="node (cell centre)", zorder=6)

    out, inn = cz[:, -1], cz[:, -2]
    ghost = (out + 1.3 * (out - inn)) * 1e3
    a.plot(ghost[:, 0], ghost[:, 1], "s", ms=9, color=C_GHOST, zorder=6,
           label="ghost node carrying the aero forcing")
    for g, o in zip(ghost, out * 1e3):
        a.plot([g[0], o[0]], [g[1], o[1]], color=C_GHOST, lw=2, ls=":", zorder=5)

    a.set_title("Five stations near the nose. Outer surface at the bottom.",
                fontsize=12)
    a.legend(fontsize=9.5, loc="upper left", framealpha=.95)
    a.text(.98, .03, "Every face has its own area, length and normal.\n"
                     "Face area is 2(pi)r times length, so it grows with radius.\n"
                     "All of it shifts as the surface recedes.",
           transform=a.transAxes, fontsize=9.5, ha="right", bbox=BOX)

    for a in ax:
        a.set_aspect("equal"); a.autoscale_view()
        a.set_xlabel("radius [mm]"); a.set_ylabel("axial coordinate [mm]")
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)

    os.makedirs("heat2d/figs", exist_ok=True)
    p = "heat2d/figs/krups_graph.png"
    fig.savefig(p, dpi=140)
    print("wrote", p)
    nf = (NI - 1) * NJ + NI * (NJ - 1)
    print(f"  nodes {NJ*NI}   faces {nf}   directed edges {2*nf}")


if __name__ == "__main__":
    main()
