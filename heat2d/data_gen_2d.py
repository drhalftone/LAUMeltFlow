"""KITTEN Core snapshots -> one .npz for the GNN.

    python heat2d/data_gen_2d.py --results kitten_core/cases/KRUPS/results \
                                 --out heat2d/data/krups_traj.npz

Cells are nodes, shared faces are edges. Connectivity never changes, but the
mesh moves as the surface recedes, so positions and edge geometry are stored
per snapshot.
"""
import argparse
import glob
import os
import numpy as np

COLS = ["T", "p", "rho_s", "char", "gas_flux", "vx", "vy", "pore_speed"]
DEPTH_FACE = (1, 2)      # corners shared with the next cell through the thickness
STATION_FACE = (2, 3)    # corners shared with the next cell along the surface


def read_snapshot(path, nj, ni):
    with open(path) as f:
        t = float(f.readline().split(":")[1])
        f.readline()
        rows = [ln.split() for ln in f if ln.strip()]
    a = np.asarray(rows, dtype=np.float64).reshape(nj, ni, 4, 10)
    return t, a[..., :2], a[:, :, 0, 2:]


def build_edges(nj, ni):
    """Directed edge list plus, for each undirected face, its corner pair."""
    idx = np.arange(nj * ni).reshape(nj, ni)
    depth = np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()])
    station = np.stack([idx[:-1].ravel(), idx[1:].ravel()])
    fwd = np.concatenate([depth, station], axis=1)
    face_corner = np.concatenate([
        np.tile(DEPTH_FACE, (depth.shape[1], 1)),
        np.tile(STATION_FACE, (station.shape[1], 1))])
    edge_index = np.concatenate([fwd, fwd[::-1]], axis=1)
    return edge_index.astype(np.int32), fwd, face_corner


def edge_geometry(corners, centres, fwd, face_corner):
    """Per face: centre distance, revolved area, and unit normal src -> dst.

    Area is that of a conical frustum, 2*pi*r_mid*L, because the problem is
    axisymmetric and the radius is the first coordinate.
    """
    c = corners.reshape(-1, 4, 2)
    src, dst = fwd
    a = c[src, face_corner[:, 0]]
    b = c[src, face_corner[:, 1]]
    seg = b - a
    length = np.linalg.norm(seg, axis=1)
    r_mid = .5 * (a[:, 0] + b[:, 0])
    area = 2 * np.pi * r_mid * length

    d = centres[dst] - centres[src]
    dist = np.linalg.norm(d, axis=1)
    n = np.stack([seg[:, 1], -seg[:, 0]], axis=1) / np.maximum(length, 1e-30)[:, None]
    n *= np.sign(np.einsum("ij,ij->i", n, d))[:, None]      # point src -> dst
    f = np.stack([dist, area, n[:, 0], n[:, 1]], axis=1)
    return np.concatenate([f, np.stack([f[:, 0], f[:, 1], -f[:, 2], -f[:, 3]], 1)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="kitten_core/cases/KRUPS/results")
    p.add_argument("--out", default="heat2d/data/krups_traj.npz")
    p.add_argument("--nj", type=int, default=90, help="stations along the surface")
    p.add_argument("--ni", type=int, default=40, help="cells through the thickness")
    a = p.parse_args()

    files = sorted(glob.glob(f"{a.results}/snapshot_*.dat"))
    if not files:
        raise SystemExit(f"no snapshots under {a.results}")
    edge_index, fwd, face_corner = build_edges(a.nj, a.ni)

    t, pos, state, eattr = [], [], [], []
    for f in files:
        ti, corners, val = read_snapshot(f, a.nj, a.ni)
        cen = corners.mean(axis=2).reshape(-1, 2)
        t.append(ti)
        pos.append(cen)
        state.append(val.reshape(-1, len(COLS)))
        eattr.append(edge_geometry(corners, cen, fwd, face_corner))

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(
        a.out,
        t=np.asarray(t, np.float32),
        pos=np.asarray(pos, np.float32),
        state=np.asarray(state, np.float32),
        edge_index=edge_index,
        edge_attr=np.asarray(eattr, np.float32),
        cols=np.array(COLS),
        edge_cols=np.array(["dist", "area", "nx", "ny"]),
        nj=a.nj, ni=a.ni)

    n, e = a.nj * a.ni, edge_index.shape[1]
    print(f"{a.out}")
    print(f"  {len(files)} snapshots, t = {t[0]:.1f} to {t[-1]:.1f} s")
    print(f"  {n} nodes, {e} directed edges, {len(COLS)} state columns")
    print(f"  file size {os.path.getsize(a.out)/1e6:.1f} MB")
    T = np.asarray(state)[..., 0]
    print(f"  T range {T.min():.1f} to {T.max():.1f} K")
    ar = np.asarray(eattr)[..., 1]
    print(f"  face area {ar[ar > 0].min():.3e} to {ar.max():.3e} m2"
          f"  ({ar.max() / ar[ar > 0].min():.0f}x spread)")
    mv = np.linalg.norm(np.asarray(pos)[-1] - np.asarray(pos)[0], axis=1).max()
    print(f"  largest node movement from recession {mv*1e3:.2f} mm")


if __name__ == "__main__":
    main()
