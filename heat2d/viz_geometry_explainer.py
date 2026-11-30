"""What the KRUPS 2D axisymmetric geometry actually is, built up in three steps.

    python heat2d/viz_geometry_explainer.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow

CASE = "kitten_core/cases/KRUPS"
SHELL = "#c9d6e0"
OUT_C, IN_C = "#183b56", "#d97706"
NOTE = dict(fontsize=9.5, ha="center", va="center")


def contour(name):
    a = np.genfromtxt(f"{CASE}/{name}", skip_header=2)
    a = a[a[:, 0] >= 0]
    return a[:, 0] * 1e3, a[:, 1] * 1e3


def shell(ax, mirror=False, faint_left=False):
    ox, oy = contour("outer.dat")
    ix, iy = contour("inner.dat")
    xs = np.concatenate([ox, ix[::-1]])
    ys = np.concatenate([oy, iy[::-1]])
    if mirror:
        al = 0.25 if faint_left else 1.0
        ax.fill(-xs, ys, color=SHELL, alpha=al, zorder=1)
        ax.plot(-ox, oy, color=OUT_C, lw=2, alpha=al, zorder=3)
        ax.plot(-ix, iy, color=IN_C, lw=2, alpha=al, zorder=3)
    ax.fill(xs, ys, color=SHELL, zorder=1)
    ax.plot(ox, oy, color=OUT_C, lw=2, zorder=3)
    ax.plot(ix, iy, color=IN_C, lw=2, zorder=3)
    return (ox, oy), (ix, iy)


def main():
    fig, axes = plt.subplots(3, 1, figsize=(8.0, 14.0), constrained_layout=True)

    # ---- 1. the real object ------------------------------------------------
    a = axes[0]
    shell(a, mirror=True)
    for xo in np.linspace(-115, 115, 9):
        a.add_patch(FancyArrow(xo, -186, 0, 40, width=1.5, head_width=7,
                               head_length=11, color="#b91c1c", alpha=.75))
    a.text(0, -200, "incoming flow, capsule falling nose-first",
           color="#b91c1c", **NOTE)
    a.annotate("NOSE\nhottest point", xy=(0, -112), xytext=(-168, -92),
               color="#111", **NOTE,
               arrowprops=dict(arrowstyle="->", color="#111"))
    a.annotate("SHOULDER", xy=(140, 2), xytext=(197, 40), **NOTE,
               arrowprops=dict(arrowstyle="->", color="#111"))
    a.annotate("AFT POLE\ncoolest", xy=(0, 107), xytext=(-150, 120), **NOTE,
               arrowprops=dict(arrowstyle="->", color="#111"))
    a.set_title("1.  The real thing: a capsule shell, sliced down the middle\n"
                "Heating is strongest at the nose and falls off toward the shoulder",
                fontsize=11)
    a.set_xlim(-245, 245); a.set_ylim(-212, 148)

    # ---- 2. why only half --------------------------------------------------
    a = axes[1]
    shell(a, mirror=True, faint_left=True)
    a.axvline(0, color="#111", lw=1.4, ls="--", zorder=4)
    a.text(0, 132, "axis of symmetry", fontsize=9.5, ha="center")
    a.text(-78, -20, "mirror image\nnot computed", color="#5b6b7a", **NOTE)
    a.text(78, -20, "this half\nis solved", color="#183b56", weight="bold", **NOTE)
    a.set_title("2.  Spin that slice about the axis and you get the whole capsule\n"
                "So only one half is solved, which is what axisymmetric means",
                fontsize=11)
    a.set_xlim(-245, 245); a.set_ylim(-150, 148)

    # ---- 3. what is actually computed --------------------------------------
    a = axes[2]
    (ox, oy), (ix, iy) = shell(a)
    m = np.genfromtxt(f"{CASE}/preparation/mesh/mesh_edges.dat", comments="#")
    a.plot(m[:, 0] * 1e3, m[:, 1] * 1e3, color="#7c8b99", lw=0.3, zorder=2)
    k = len(ox) // 4
    a.annotate("OUTER surface\nheat arrives here\nand it burns away",
               xy=(ox[k], oy[k]), xytext=(168, -112), color=OUT_C, **NOTE,
               arrowprops=dict(arrowstyle="->", color=OUT_C))
    j = len(ix) * 3 // 4
    a.annotate("INNER surface\nsealed and insulated,\nkeep this cool",
               xy=(ix[j], iy[j]), xytext=(150, 95), color=IN_C, **NOTE,
               arrowprops=dict(arrowstyle="->", color=IN_C))
    a.annotate("", xy=(ox[0], oy[0]), xytext=(ix[0], iy[0]),
               arrowprops=dict(arrowstyle="<->", color="#111", lw=1.6))
    a.annotate("25.4 mm thick\n40 cells across", xy=(1, -100), xytext=(-75, -150),
               **NOTE, arrowprops=dict(arrowstyle="->", color="#111"))
    a.annotate("90 cells run\nalong the surface", xy=(ox[k * 2], oy[k * 2]),
               xytext=(-62, 40), color="#444", **NOTE,
               arrowprops=dict(arrowstyle="->", color="#444"))
    a.set_title("3.  What the solver computes: 40 x 90 = 3,600 cells\n"
                "Radius is distance from the axis, axial is position along it",
                fontsize=11)
    a.set_xlim(-120, 245); a.set_ylim(-185, 148)

    for a in axes:
        a.set_aspect("equal")
        a.set_xlabel("radius [mm]"); a.set_ylabel("axial coordinate [mm]")
        for s in ("top", "right"):
            a.spines[s].set_visible(False)

    os.makedirs("heat2d/figs", exist_ok=True)
    out = "heat2d/figs/krups_geometry.png"
    fig.savefig(out, dpi=135)
    print("wrote", out)


if __name__ == "__main__":
    main()
