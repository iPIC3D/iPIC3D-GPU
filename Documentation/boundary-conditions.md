# Boundary conditions

[Documentation index](../README.md#documentation)

## Boundary codes

Every face has a field code (`bcEMface*`, required, also on periodic faces, where it is unused) and a particle code (`bcPface*`, default `1`).

| `bcEMface*` | Field boundary |
|---|---|
| `0` | Perfect electric conductor at rest, a *conductor* in these pages |
| `1` | First-order perfect magnetic conductor: ghost E_n = B_t = 0, ghost E_t and B_n copy the face node (cell B_n: the first cell), no boundary rows |
| `2` | Open face: inflow, outflow or lateral, from its `bcPface*` (below) |

| `bcPface*` | Particle boundary |
|---|---|
| `0` | Exit: the particle is removed |
| `1` | [Specular reflection](#particles-on-a-reflecting-face) |
| `2` | [Open inflow](#open-inflow-faces): deleted near the face; species with `rhoINJECT > 0` are refilled with a Maxwellian |
| `3` | [Open outflow](#open-outflow-faces) |

Any other field or particle code stops the run at startup.

The fields of an open face (`bcEMface* = 2`) follow its particle code, by the same rule on every face:

| `bcPface*` | Open face for the fields |
|---|---|
| `2` | **Field inflow face**: its fields are tied to E0 = −(u0×B0)/c, with `u0` the drift of species 0, the field in which the inflowing plasma drifts. The field rules below that name E0 apply to field inflow faces only |
| `3` | **Outflow face**: the [outflow closure](#open-outflow-faces) |
| `0`, `1` | **Lateral face**: no rows of its own and no closure; B as in the [absorbing layer](#absorbing-layer-on-open-faces) section |

An **open inflow face** is a face with `bcPface* = 2`, whatever its `bcEMface*`.

Startup and `--check` warn when an axis with an active particle inflow or outflow face has six or fewer global cells. Each open particle face uses three cell layers.

## Boundary keys

| Key | Default | Description |
|---|---|---|
| `yes_sal` | `1` | [Absorbing layer](#absorbing-layer-on-open-faces) on open faces |
| `n_layers_sal` | `3` | Layers of the absorbing layer, or, with `yes_sal = 0`, of the fixed and copied layers. At least 1 with the layer on; a count that does not fit in the ranks on an open face (about their cells along the normal) stops the run. With several ranks along the normal of a field inflow face, the ranks on the face need at least `n_layers_sal` + 1 cells along it, so that the E layers end before the nodes they share with the next rank |
| `sal_tangential_B` | `1` | `1`: blend only the tangential B. `0`: all three components |
| `ApplyInflowBcsEImage` | `1` | Rows of the field inflow faces in the Maxwell image, see [below](#boundary-rows-of-the-implicit-solve) |
| `OutflowLayerFields` | `solved` | Fields on the [outflow layers](#open-outflow-faces): `solved` or `copy` |
| `ForceWallB` | `0` | [GEM and ForceFree wall forcing](cases.md#wall-forcing) |
| `OpenFaceSheath` | `0 0 0 0 0 0` | One 0/1 flag per face (Xleft Xright Yleft Yright Zleft Zright): a [sheath](#sheath-of-the-open-inflow-faces) at the inner edge of the layer of each flagged open-inflow face |
| `OpenFaceZeroCurrent` | `0 0 0 0 0 0` | Select [zero-current particle outflows](#zero-current-particle-outflows) in Xleft, Xright, Yleft, Yright, Zleft, Zright order |
| `OpenFaceZeroCurrentCycles` | `50` | Feedback relaxation time in cycles, at least 1 |
| `OpenFaceNeutralBand` | `0 0 0 0 0 0` | Select [neutral outflow bands](#neutral-outflow-bands), in the same order. Not together with `OpenFaceZeroCurrent` |
| `OpenFaceNeutralBandCycles` | `50` | Relaxation time of the neutral bands in cycles, at least 1 |
| `OpenFaceReportCycle` | `300` | Interval in cycles of the log reports of the [sheath](#sheath-of-the-open-inflow-faces), the [zero-current outflows](#zero-current-particle-outflows) and the [neutral bands](#neutral-outflow-bands); `<= 0` disables them |

## Boundary rows of the implicit solve

Each boundary condition is split into a linear part in the image row and a constant part in the right-hand-side row, so that the image M·v the Krylov solvers evaluate stays linear.

| Face | Image row | Right-hand-side row |
|---|---|---|
| Field inflow, with `ApplyInflowBcsEImage = 1` | v | E0 |
| Conductor, tangential components | v_t | 0 |
| Conductor, normal component | The interior row, read through the conductor image | The interior right-hand side, read through the image |
| Every other face | The operator's | The physical right-hand side |

Where a field inflow face meets a conductor, the inflow rows win.

GMRES meets the identity rows only to `GMREStol`. The solved E(n+θ) and the initial E are therefore set to the right-hand-side values on those nodes: E0 on the inflow rows, E_t = 0 on the conductor rows.

## Fields on a conductor

The tangential E on a conductor at rest is zero. The identity rows impose E_t = 0 on the face nodes; where conductor faces meet, every component is tangential to one of them, so all three are 0. The wall E is not E0: a wall at rest does not carry the drift field of the plasma.

Beyond the wall the fields are their image in the conductor, which keeps E_t = 0 and reverses the charges and tangential currents:

- E_n and B_t are even about the wall: ghost node = node 2, the first inside.
- E_t and B_n are odd about their wall values (0 for E_t, the frozen W for B_n): ghost node = 2·face − node 2.

The mover reads these ghost nodes for a push ending beyond the wall.

**Cell B.** Since E_t is fixed on the wall, Faraday's law freezes the normal B there:

- Tangential B: ghost = first cell.
- Normal B: its change is odd, so the wall value stays at its initial W: ghost = 2W − first cell.

W is the mean of the node B_n over the 4 face nodes of each cell face, taken from the initial field or the checkpoint when the solver starts. Each face node then carries the mean of the W of its 4 cell faces for the whole run, and Faraday's law conserves divC2N(B) on them. A restart takes W from the checkpoint's node B, which averages W once more along the wall; this is exact for a wall field that is uniform or linear along the wall.

**Normal E on the wall.** The face node's normal row is the [interior row](field-solver.md#scheme) read through the conductor image, in which the image charge is opposite:

- *Ghost cells:* the gradients of E have the image of E, with ∂_n E_n and ∂_t E_t odd. The charge-like ∇·(μE) and ρ̂ are odd, so the face row's Gauss term ∂_n(·) is twice the wall-cell value over Δ.
- *Cell charge:* the solve's ρ_c reads the face-node charge as 0 (real plus image). The output densities keep the folded charge.
- *Wall-cell divergences of Ĵ and μE:* they read the face's tangential components as 0 and its normal component as stored. The face Ĵ_n is the image current, the change of the induced wall charge.
- *Ĵ on the face:* its pressure term −(Δt/2)∇·Π has the ghosts of a current's image, so its tangential part interpolates to 0 on the face node. Ĵ_t is set to 0 after it is formed, and the Ĵ smoothing keeps it 0 through its odd ghosts, which makes it the adjoint of the E smoothing.

With these, the Gauss term of the interior rows sums by parts up to the wall, as energy consistency requires. A face row without it, or with a copy ghost of the charge, leaves a wall term that drives a growing wall mode at θ = ½. The vacuum standing wave between the walls conserves energy at θ = ½ to round-off (unit test `maxwell_conductor_modes`).

## Particles on a reflecting face

With `bcPface* = 1`, a particle is reflected specularly on the face, inside its push:

- A push that would end beyond the face is shortened until it ends on it, to 10⁻⁶ of the smallest cell size, in at most 5 refinements of its duration.
- The normal velocity is reversed there; on an edge or corner, for every reflecting face reached.
- The rest of the step is pushed from the face, and further bounces in the same step are treated alike.

Every part of the step is the mover's own implicit push, with the fields at its own mid position, so no force acts across the face. This holds for the standard push and for each subcycle of the relativistic one, on any face and in any decomposition.

A step takes at most 10 pushes. After them, the rest of the step is one free push, and a particle left beyond the face is mirrored back. Only reflecting faces closer than one step's flight, or a gyration the step does not resolve (ΩΔt well above 1), reach that limit.

## Open inflow faces

With `bcPface* = 2` (any face, whatever its `bcEMface*`), every particle of every species that ends a push in the last 3 cells before the face is deleted, so planetary species leave the domain there. For every species with `rhoINJECT > 0`, the GPU then refills those cells with a drifting Maxwellian (`rhoINJECT`, the species' drift and thermal speeds), every cycle, with the same particles per cell as the initial loading. A drawn velocity at or above c is drawn again. Injecting species need nonzero charge-to-mass ratio and a drift and thermal spread that admit a velocity below c. On a face with a [sheath](#sheath-of-the-open-inflow-faces), the crossings of the inner edge of the layer decide instead: a particle that would leave or enter can be turned back.

Each rank refills the part of each global inflow band that it owns. Where bands overlap, including opposite faces of a thin domain, each cell is refilled once in face order (X-left through Z-right).

Each injected particle has its own Philox stream, set by the cycle, species, global cell and sub-cell, so ranks inject different plasma, the injection does not depend on `XLEN`, `YLEN` or `ZLEN`, and a restart repeats it.

## Sheath of the open-inflow faces

`OpenFaceSheath` flags the open-inflow faces (`bcPface* = 2` on an axis not periodic for the particles) that get a sheath at the inner edge of their layer; a flag on any other face stops the run at startup.

The layer of an open-inflow face is a reservoir that does not change. Where the plasma next to the face differs from it (denser, hotter, or with electrons that cross the edge faster than the ions), the box gains a net charge through the edge every cycle, and nothing returns it. A plasma holds the net current through such a boundary at zero with the potential step of a sheath, a few Debye lengths thick, which the grid does not resolve. The code applies the step to the particles that cross the edge, one step φ (the potential of the box over that of the layer) per patch of the face.

**Patches.** The patches are 4 cells along each axis of the face, laid out over the cells of the box of the domain, whatever the ranks. Along an axis they start at the inner edge of the layer of an open-inflow face at its low end (or at the first cell) and stop at that of its high end; the last patch takes the remaining 4–7 cells, and an interior shorter than 4 cells has one patch. A cell of a layer counts for the patch next to it, so a patch never overlaps the layer of another face, where it would see only part of the exchange. Each rank holds the patches of its faces: a rank boundary that cuts a patch makes two patches, one on each side.

**Crossings.** A crossing counts for the patch where the straight segment from the start to the end of the push meets the inner plane of the layer. v_n is the velocity along the face normal at the end of the push, and the normal energy is the nonrelativistic m v_n²/2 with both movers.

- A particle of the box that ends its push in the layer gains qφ: if v_n²/2 + (q/m)φ < 0 it cannot leave, and is reflected at the edge (position and normal velocity mirrored) instead of deleted. These are the slow electrons where φ > 0 and the slow ions where φ < 0. If the rest of its push ends in another layer, that crossing is tested in turn.
- A particle of the layer with q < 0 that ends its push in the box pays qφ: if v_n²/2 < (q/m)φ it is returned to the layer, that is, deleted. An electron that enters where φ < 0 is slowed to v_n' = √(v_n² − 2(q/m)φ). The ions of the layer always enter with their velocity, so the step never stops the inflow; electrons that enter where φ > 0 keep theirs.
- A push that enters two layers is tested at the first plane it meets; exactly simultaneous hits are taken in x, y, z order. A push between two layers that passes through the box enters, then leaves; one that stays within the layers counts for nothing.
- A crossing where the particle had already left the domain, through an outflow or exit face, counts for nothing. Inside the copy band of an open outflow face (its last 3 cells) the sheath does not act: a particle turned back there would stay in the band and make a copy each time it crossed the edge of the band inward.

Gyromotion that crosses the plane and returns within one push is not seen.

**Steps.** Each cycle the mover adds up, per patch, the net charge g the box gained through it and the charge m that reached its edge, crossed or turned back. After the movers of all species, the level u of the patch moves by 0.1 (g + 0.01 Q)/m̄, at most 0.5 per cycle, with Q the net charge gained in all and m̄ the running mean of m over the earlier cycles (weight 0.05; in the division, at least the charge of one refilled macro-particle of the reference species). u stays within ±4.4, and φ = 0.25 (T/e) sinh u, so a step is at most 10 T/e: of the electrons a higher step acts on, hardly any passes it. T/e = (u_th² + v_th² + w_th²)/(3 |q/m|) is the thermal energy per charge of the reference species, the first refilled species (`rhoINJECT > 0`) with q < 0 and a thermal spread, otherwise the first refilled one with a thermal spread; without one the run stops at startup. The levels stay at 0 during the first 20 cycles, in which m̄ is measured: the initial particles sit on a lattice inside the cells, so hardly any reaches an edge in the first cycle.

At an unsaturated steady state g = 0 and Q = 0: the net charge the box gained through each patch returns to zero. The response takes 100–200 cycles, on purpose: where B runs along a face the particles cross the edge back and forth as they gyrate, and a step that followed every crossing would turn that noise into a net current. For fixed distributions the outward current rises monotonically with φ, so the balance is unique, and it is reached where the currents at the two step limits bracket zero; a common drift and a larger electron thermal spread suffice for a neutral, singly charged wind. The step lets the fast electrons out and turns the slow ones back, so the face loses electrons only as fast as the ions leave: the box holds somewhat more plasma, with cooler electrons, than without the sheath.

**Log, checkpoints, ranks.** In normal output builds, every `OpenFaceReportCycle` cycles the log gives, per face, the net charge gained and the mean, least and largest step in units of T/e. Benchmark modes 1 and 2 skip this report and still advance the sheath each cycle. Each rank on a flagged face saves its controller levels, ledgers and mean exchanges in its [checkpoint file](restart.md#checkpoint-content), and a restart restores them and rebuilds the potential steps, also onto another layout of the ranks. The patches need cells between the layers of the open-inflow faces along every axis. Where more than one rank lies along the normal of a flagged face, the ranks on the face must hold the 3 cells of the layer and more than c Δt beyond it, so that no particle of another rank, which has no sheath of that face, reaches the layer in a push. The run and the [input check](tools.md#input-check) stop otherwise.

## Open outflow faces

**Fields.** On every face with `bcEMface* = 2` and `bcPface* = 3` on a non-periodic axis, the last L = max(3, `n_layers_sal`) cells before the face form its outflow layer, beyond the reference plane x_s, L cells inside the face. The solve sees the layer as neutral, with the current and pressure of x_s. The reference must be an interior node outside both outflow copies on that axis. A magnetic layer copy likewise needs an interior reference cell. The run reports the face and stops at startup if its local extent cannot supply the reference.

- `OutflowLayerFields` sets the fields on the layer after each solve:
  - `solved` (default): the solver's E and B are kept, so they satisfy Faraday's and Ampère's laws as inside, with the layer's neutral charge and copied current. Only the ghost node and ghost cell beyond the face are copied from the face, the zero-gradient continuation the solver assumes.
  - `copy`: E and B are copied from x_s, a flat continuation. This holds the field at the face at its x_s value, removing the outward push of a tangential field that weakens toward the face. Where slow plasma drains through the face along field lines tied elsewhere, the flux then piles up behind x_s. With several ranks along the normal, the ranks on the face need at least L + 1 cells along it, so that the E copy ends before the nodes they share with the next rank.
- Before each solve, the species densities on the layer are set to the x_s values, rescaled to equal positive and negative charge, (ρ₊ + |ρ₋|)/2 each. Where a node of x_s holds charge of one sign only, the layer nodes in its line are emptied. J_s and the pressure tensors are copied from x_s.
- The predicted charge ρ̂ is zero on every cell beyond x_s, including the cell between x_s and the first layer node.
- Inside the solver, the face is closed with a zero-gradient ghost node.
- With `divBCorrection`, the cleaning corrects B on every cell, the layer included.

The written `rho`, `J` and pressure on the layer are these neutralised or copied values; the written E and B are the copied or solved fields.

**Particles (every face with `bcPface* = 3`).** A particle ending a push beyond the face is deleted. The plasma beyond the face is the last 3 cells shifted 3 cells outward, moving as its sources, so a particle that crosses the plane 3 cells inside the face inward during the push re-enters: a copy with its new velocity and charge is appended at its end position shifted 3 cells outward, and pushed from the next cycle.

Beyond an edge or corner between such faces the plasma is shifted across each of them, so a particle crossing these planes of two faces in one push gives three copies, and of three faces seven. A copy is kept if it lies inside the domain and outside the injection layers of the open inflow faces. A copy beyond a periodic boundary is wrapped like any particle: by the mover when the rank is alone along that axis, otherwise by the particle exchange.

### Zero-current particle outflows

Use this control only where the net current through the bands of each rank should vanish. B sets the current through any part of a face (Ampère's law), and where it drives opposite currents through the parts of a face that different ranks hold, as in a magnetotail split along y, the control saturates and charges its bands. The [neutral bands](#neutral-outflow-bands) have no such limit.

`OpenFaceZeroCurrent` accepts a flag of 1 on a nonperiodic particle face with `bcPface* = 3`. On each rank, all selected outflow bands share one feedback factor. It targets zero mean net charge across those bands together. Currents on two selected faces can cancel.

The mover accumulates the signed charge of accepted copies minus the signed charge lost through the selected faces. When a long flight reaches the face through MPI exchange, the rank on the selected face records the loss. For a particle ending beyond several outflows, the first face in input order owns the loss. Where an existing open-inflow sheath meets a copy band, the controller also counts charge crossing the sheath edge in that band. If one diagonal copy belongs to several bands, the first involved axis in x, y, z order owns it. A copy owned by an unselected face keeps its source weight.

For negative species that supply copies, a new copy carries its source weight times `g`. Positive species keep their source weights. The controller estimates the negative source charge available per cycle, `C`, using a running mean with weight 0.01. Given cumulative net charge `Q` and relaxation time `τ = OpenFaceZeroCurrentCycles`, it adds `Q/(4τ)` to its integral `I`, then sets `g = 1 + (Q + I)/(Cτ)` for the next push. The factor is limited to [0.5, 2]. Balance requires enough returning negative charge to cancel the imbalance within these limits; when no negative species supplies copies the factor stays at 1. The integral advances only as far as the applicable factor limit in each cycle. A descendant copy inherits its source weight, so successive multipliers compound.

Every `OpenFaceReportCycle` cycles, normal output builds log per species the net charge gained, the copy factor averaged over the ranks with selected bands, and the mean source charge copied per cycle. A [checkpoint](restart.md#checkpoint-content) keeps the controller state, and a restart computes `g` from it for the next push. Where more than one rank lies along the normal of a selected face, the ranks on the face must hold more than the 3 cells of its band: the controller of a rank counts the copies and the losses of its own bands. If a transverse open inflow can delete a particle, the outflow rank must span at least a full flight of length c Δt. With a transverse sheath it needs more than c Δt beyond its copy band so the rank that evaluates the sheath can also account for the crossing. The run and the [input check](tools.md#input-check) stop otherwise.

### Neutral outflow bands

The field solve takes the outflow layer as neutral, so no electric field removes a net charge that the particles build up there. `OpenFaceNeutralBand` keeps the band of each flagged face neutral: the last 3 cells before a nonperiodic face with `bcPface* = 3`, where the copies refill the plasma. The current through the band stays free, as B sets it: a band stays neutral when as much current leaves it as enters.

**Patches.** Each band is divided into patches of 16 × 16 face cells (the last patch of an axis also takes the cells left over), the same for any number of ranks; a patch cut by a rank boundary is controlled in its pieces. The cells of the open-inflow layers, which the injection refills, belong to no patch. A cell in the bands of several flagged faces belongs to the first one in input order.

**Control.** After each cycle's moments, the net charge Q of every patch is the sum of the node densities of all species over its cells, taken before the layer is neutralised for the solve. In the next cycle the number of the negative copies that land in the patch is multiplied by g: a copy is dropped with probability 1 − g, or doubled with probability g − 1. The second copy has the velocity, the charge and the depth under the face of the first, at a random place in the same patch. The copies of positive species, and those that land on another rank, stay as they are. With C the mean charge per cycle of the negative copies before the control acts (the plain mean of the first 100 cycles, then a running mean of weight 0.01) and τ = `OpenFaceNeutralBandCycles`, the integral I advances by Q/(4τ) per cycle, and g = 1 + (Q + I)/(Cτ) within [0, 2]. I itself is kept within ±Cτ, the range of g, whatever Q: if it stopped each time the noise of Q takes g to a limit, a charge would remain in the patches whose g is near one. A patch without negative copies has g = 1.

Macro-particle charges do not change, unlike with the zero-current control. A copy that moves in and crosses the edge of the band makes a copy in turn, so charges scaled by g would compound: where a fraction r of the electrons returns, their variance grows without bound once r g² > 1, and in slow plasma a few macro-particles end up with the charge of whole cells.

A charge that the control meets decays in 2τ cycles if nothing else removes it. Where the plasma carries it out of the band in T cycles, most of it goes faster, and a steady source is compensated in about 4τ(1 + τ/T) cycles. At the default τ that is about 300 cycles for plasma that crosses the band in 110, and 550 to 700 where the copied electrons leave it in 20 to 30, as in our 3D magnetotail runs. A longer τ lowers the noise of g, which is the noise of Q over Cτ, and slows this response. The largest charge the control can cancel is CT, at g = 0 or 2: 2 to 3 % of the ions of the band in those runs. A patch that needs more stays charged, with g at its limit.

**Log, checkpoints, ranks.** Every `OpenFaceReportCycle` cycles, normal output builds log per flagged face the net charge in its band and the mean, least and largest g of its patches. Each rank saves I and C of its patches in its [checkpoint file](restart.md#checkpoint-content); a restart restores them, also onto another layout of the ranks, and computes g from the charge of the restored particles. No rank waits for another, and nothing is copied to the host outside these reports and checkpoints. The patches need cells between the layers of the open-inflow faces along every axis. Where more than one rank lies along the normal of a flagged face, the ranks on the face must hold more than the 3 cells of the band. The run and the [input check](tools.md#input-check) stop otherwise.

## Absorbing layer on open faces

With `yes_sal = 1` (the *SAL* of the run log), every cycle blends B toward B0 on the cell layers 0…`n_layers_sal` of every field inflow and lateral face, after Faraday's law and before B is interpolated to the nodes; an [outflow face](#open-outflow-faces) takes its E and B as `OutflowLayerFields` sets. Field inflow faces also blend E toward E0 on their node layers 0…`n_layers_sal`, after the solve. The weight s rises linearly from 0 on the ghost layer by 1/`n_layers_sal` per layer to 1 inside, so the face node of E and the first cell of B get 1/`n_layers_sal`.

- `sal_tangential_B = 1`: only B_t is blended; B_n follows Faraday's law. Blending B_n would create ∇·B of about (B_n − B0_n)/(`n_layers_sal` Δx) every cycle; the B_t blend creates only (1 − s) ∂_n B_n, which the [∇·B cleaning](field-solver.md#b-cleaning) removes.
- `sal_tangential_B = 0`: all three components are blended.

Without the layer (`yes_sal = 0`):

- Every field inflow face holds E0 on its node layers 0…`n_layers_sal` after the solve and B0 (all components) on its cell layers after Faraday's law.
- On a lateral face, E is left as solved and B on those layers is copied from the next cell layer inward.
- An outflow face takes its E and B as `OutflowLayerFields` sets.

The B treatment of an open face runs only on the ranks on that face with at least 9 cells along its normal, a gate meant for the flat direction of a 2D run. On a thinner rank of any other direction it is skipped, and the startup report warns (also with the [input check](tools.md#input-check)): use fewer ranks along that direction.

## Planet surface (`Dipole`, `Dipole2D`)

| Key | Default | Description |
|---|---|---|
| `Planet_radius` | `5.0` | Planet radius R |
| `x_center_planet`, `y_center_planet`, `z_center_planet` | `5.0` | Planet centre; `Dipole2D` ignores `y_center_planet`, except in the [exosphere source](particles.md#exosphere-ionisation), whose distance is three-dimensional |
| `planetReflectionType` | `1` | `1`: diffuse reflection; `0`: specular. Any other value stops the run at startup |
| `PlanetReflectMinRadius` | `1.05` | m: a reflected particle is placed at least m R from the centre (below). At least 1 |
| `PlanetDiagnosticsCycle` | `DiagnosticsOutputCycle` | Interval of `PlanetBC.txt`; `<= 0` disables it |

The dipole field has its own keys, see [Simulation cases](cases.md#case-specific-keys).

Each rank balances absorption locally. Within each charge sign, it ranks hits across species by relativistic kinetic energy per unit species charge magnitude, `K/|q_s| = (γ − 1)c² / |qom|`. The Lorentz factor uses all three velocity components. Macroparticle weight enters the charge balance only.

- **Absorption.** Take electrons in descending order of this ratio while each one brings the absorbed electron charge closer to the incident ion charge plus the carried balance. A tie reflects the marginal particle. If the electrons run out with a positive imbalance, apply the same rule to the ions, targeting the absorbed electron charge minus the previous balance. Otherwise absorb all incident ions.
- **Carry.** Add the absorbed ion charge and subtract the magnitude of the absorbed electron charge from the previous balance. A rank with only ion hits and zero carry reflects every ion. The carry persists across cycles and [restarts](restart.md#restart-remapping).
- **Reflection.** For a push ending at radius `r`, place a surviving particle on the same ray at `max(PlanetReflectMinRadius × R, 2R − r)`. At the centre the ray points along +x. In `Dipole2D` the radius and normal use the x-z plane and the particle retains its y coordinate. The same rule handles particles initially loaded inside the planet. Within one cell diagonal of the surface, a reflected particle can still deposit part of its charge on a planet node.
- **Velocity and exchange.** Specular reflection reverses an inward normal velocity. Diffuse reflection preserves speed and samples the outward hemisphere with the Lambert cosine law. Its seed depends on cycle, rank and charge sign. The exchange sends the particle to its owner. At a domain face it applies the configured particle boundary condition described above.

Before the field solve, each species' density on the planet nodes is reset to its initial value. The external dipole field is zero on the same nodes, including the surface.

Every `PlanetDiagnosticsCycle` cycles, rank 0 appends a row to `SaveDirName/PlanetBC.txt`. A row labelled N covers `NCycles` cycles ending at N−1. A checkpoint or the end of the run closes any partial interval. Each write resets the interval counts, charge magnitudes and cutoff statistics. The signed surface balance carries into the next interval.

| Columns | Meaning |
|---|---|
| `Nhit[s]`, `Nabs[s]`, `Qhit[s]`, `Qabs[s]` | Incident and absorbed macroparticle counts and charge magnitudes for species s |
| `Qres_sum`, `Qres_max`, `Qres_min` | Sum and extremes of the signed rank balances at the end of the interval |
| `Ecut_e`, `Ecut_i` | Mean energy per unit charge at the electron or ion cutoff, over rank-cycles with a finite cutoff between absorbed and reflected particles. An empty sample gives `nan` |
| `RankCycles`, `ElecLimited`, `IonsOnly` | Rank-cycles with any hits, with insufficient electron charge after absorbing all electrons, and with ion hits alone |

A fresh run starts a new file. A restart with matching columns keeps complete rows through the resume cycle and drops a partial trailing row. Later rows are replaced as the run advances. If the columns differ, the old file is preserved as `PlanetBC_before_cycle<N>.txt`, with a numeric suffix if that name already exists.
