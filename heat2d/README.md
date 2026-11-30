# 2D heat-shield surrogate

Work on the 2D axisymmetric case. Nothing here yet.

The reference solver is **KITTEN Core**, in `../kitten_core`
(gitignored, local only). Scope, open decisions and risks are in
`../docs/heat_TPS/2d_ablator_kickoff.md`.

## What the solver gives you

`cases/KRUPS` is a 539.1 s trajectory on a 40 x 90 axisymmetric mesh, 25.4 mm
TACOT shell, with charring, Darcy flow, radiation, blowing and thermochemical
recession. `snapshots.dat` requests 100 field snapshots; each writes
`results/snapshot_NNN.dat` with, per node:

```
x_m  y_m  T_K  p_Pa  rho_s_kg_m3  char_fraction
gas_flux_magnitude_kg_m2_s  pore_velocity_x_m_s  pore_velocity_y_m_s  pore_speed_m_s
```

That is the training data, already built in. No write statements need adding.

## Two things that differ from the 1D work

1. **The mesh is structured** (a mapped body-fitted grid, the `2 40 90` record in
   `KRUPS.in`), so a convolutional network remains substitutable here. See the
   architecture honesty section in `../CLAUDE.md`.
2. **The surface recedes and the mesh moves with it**, via swept-volume ALE
   remapping. Node coordinates change every step, and the domain shrinks during a
   rollout. The 1D solver never did this and it is the hardest new piece.

## Validation

Unlike the 1D work there is reference data: the eight Ablation Workshop cases
(`cases/AWS_tc*`) ship with reference curves, and `verification/` holds
full-KITTEN2 outputs compared to 1e-7 by `tools/compare_aws.sh`. The KRUPS
reference curves are weaker, being archived KITTEN2 output of unestablished
source revision, not measurements.
