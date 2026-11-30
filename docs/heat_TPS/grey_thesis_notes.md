# Thesis notes

- KITTEN Core builds and runs. KRUPS/KREPE-2 capsule, 539 s, 1951 steps, **93 s wall**. No port, no write statements: it emits 100 full-field snapshots natively.
- Snapshot row = `x y T p rho_s char_fraction gas_flux vx vy pore_speed`. Cells are depth-first, so a file reshapes to `(90, 40)`.
- Graph: **3,600 nodes** (cells), **7,070 faces** / 14,140 directed edges, plus ghost nodes carrying the aero forcing.
- Max 4 neighbours, because finite volume couples through **shared faces**. A diagonal cell shares only a corner, so zero area, zero flux, no edge.
- FVM vs FEM: FVM unknown is a cell average, coupling face-to-face, 4 neighbours. FEM unknown is at vertices, coupling through shared elements, 8 neighbours. EE699 is FEA, so it needs the FEM graph.
- **The architecture argument, stated honestly.** Uniform structured (1D): every edge identical, a CNN is exactly equivalent. Stretched structured (KRUPS): face areas vary ~140x with radius, so edge features finally carry information, but it is still a lattice and a CNN still works given geometry as channels. Unstructured: no grid position, no kernel to slide, no CNN analogue. **Irregular geometry is not the argument. Irregular connectivity is.**
- KITTEN only does mapped structured grids, so this project cannot supply the unstructured case. EE699 is the first one that can.
- **Why a GNN suits FVM:** the mesh is already a graph, so a flux-form update is natural to express, and antisymmetric edge fluxes make conservation exact by construction. The graph does not supply conservation, it supplies the right place to put it. **Why it suits FEA:** element assembly already gathers contributions onto shared nodes, so message passing matches the discretization rather than analogising to it.
- **TODO: build a CNN baseline.** The data is a 90x40 image, so roughly a day. It turns the weakest point in the thesis from a concession into a measurement.
- New in 2D, and the hardest part: **the surface recedes and the mesh moves with it** (1.88 mm at the nose, 0.36 mid, 0.03 aft, done by t=70 s). Edge features must be recomputed every step, and the domain shrinks during a rollout.
- Validation exists this time: our run sits exactly on the archived full-KITTEN2 reference, and the eight Ablation Workshop cases ship with reference curves.
- **Speed is not the selling point here.** 93 s is cheap, so the surrogate must earn its place on the physics-structure finding, not the speedup.

Figures in `heat2d/figs/`: `krups_geometry`, `krups_graph`, `fv_vs_fe_graph`, `why_graph`, `krups_temperature`, `krups_summary`.
