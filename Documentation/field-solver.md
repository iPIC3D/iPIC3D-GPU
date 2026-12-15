# Field solver

[Documentation index](../README.md#documentation)

## Scheme

Each cycle solves implicitly for E(n+θ), with δ = cθΔt:

(I+μ)E − δ²(∇²E + ∇∇·(μE)) = Eⁿ + δ(∇×Bⁿ − (4π/c)Ĵ) − 4πδ²∇ρ̂

μ is the implicit susceptibility, and Ĵ and ρ̂ are the implicit (hat) moments. The solved field is then used as follows, with S the smoothing:

| Use | Field |
|---|---|
| Particle mover | S(E^{n+θ}) |
| Faraday's law, Bⁿ⁺¹ = Bⁿ − cΔt ∇×E^{n+θ} | The unsmoothed E^{n+θ} |
| Advance, Eⁿ⁺¹ = (S(E^{n+θ}) − (1−θ)Eⁿ)/θ | S(E^{n+θ}) |

Boundary rows of the solve are described in [Boundary conditions](boundary-conditions.md#boundary-rows-of-the-implicit-solve).

## Parameters

| Key | Default | Description |
|---|---|---|
| `SolverType` | `GMRES` | `GMRES` and `FGMRESBlockJacobi` share the Maxwell restart settings. The latter uses communication-free point-block Jacobi preconditioning. `Chebyshev` uses semi-iteration without either [run guard](#run-guards). The last two methods are experimental. Unknown values stop the run at startup. |
| `GMRESRestartLength` | `20` | Maximum Arnoldi steps per Maxwell GMRES or FGMRES cycle, from 1 to 64 |
| `GMRESMaxRestarts` | `200` | Maximum cycles per Maxwell solve, including the first, at least 1 |
| `GMREStol` | `1e-3` | Relative tolerance in (0, 1) for the Maxwell Krylov solvers. GMRES stops when ‖r‖ < `GMREStol` ‖r₀‖, where r₀ is the residual of Eⁿ. Flexible GMRES also accepts equality. Both keep a warm start with ‖r₀‖ ≤ `GMREStol` ‖b‖ without iterating. |
| `BlockJacobiSweeps`, `BlockJacobiOmega` | `1`, `1.0` | At least one sweep is required. A single sweep multiplies the inverse-block result by `BlockJacobiOmega`, which must be nonzero. Multiple sweeps start with the undamped result. Zero relaxation skips the remaining updates. |
| `ChebyshevMaxIter` | `20` | Polynomial steps, at least one for `SolverType = Chebyshev` |
| `ChebyshevEigMin`, `ChebyshevEigMax` | `0.0` | Nonpositive inputs select 1 for the lower bound and power iteration for the upper bound. The effective upper bound must be at least the lower bound |
| `Smooth`, `SmoothNiter` | `1.0`, `6` | [Smoothing](#smoothing) coefficient in [0, 1] and nonnegative integer pass count. `Smooth = 1` or `SmoothNiter = 0` disables it |
| `HaloOverlap` | `0` | `1`: [overlap the halo exchanges](#overlapped-halo-exchange) with computation |
| `PoissonCorrection`, `PoissonCorrectionCycle` | `no`, `10` | ∇·E correction (`yes`) and its interval, at least 1 when on |
| `PoissonCorrectionPlanetCells` | `-1` | For p ≥ 0 in a planet case, zero the div(E) correction source in cells centred within R + p Δx of the planet centre (x-z distance in `Dipole2D`). This excludes their local Gauss error before the solver projects out its null space. The potential and electric-field correction still extend into the masked region. A negative value disables the mask. |
| `PoissonCorrectionExcludeOpenLayers` | `0` | Set to `1` to omit the outer three cells on every open particle inflow or outflow face from the div(E) correction source. At `0` those cells contribute normally. |
| `divBCorrection`, `divBCorrectionCycle` | `no`, `10` | ∇·B cleaning (`yes`) and its interval, at least 1 when on. Needs at least 2 cells along every non-periodic direction |
| `DivCleaningRestartLength` | `60` | Maximum Arnoldi steps per FGMRES cycle for both divergence corrections, from 1 to 64 |
| `DivCleaningMaxRestarts` | `66` | Maximum cycles per correction solve, including the first, at least 1 |
| `DivCleaningTol` | `1e-6` | Relative tolerance of both corrections, in (0, 1) when one is on |
| `PoissonChebMaxIter` | `20` | Operator applications of the corrections' Chebyshev preconditioner. A nonpositive count gives the identity preconditioner and reuses the Arnoldi basis |
| `PoissonChebEigRatio` | `300` | Floor of its lower eigenvalue bound, λ_max / ratio. `0` or below uses the exact bounds |
| `PoissonChebRescaleEigMin`, `PoissonChebRescaleEigMax` | `1.0`, `1.0` | Factors on its lower and upper bounds. An inverted interval stops the run |
| `SolverSourceGrowthLimit` | `100` | [Guard](#run-guards) on the growth of ‖b‖; `0` disables it |
| `SolverStopOnNonConvergence` | `1` | [Guard](#run-guards) on non-converged solves; `0` only warns |

### Chebyshev intervals

Maxwell checks explicit bounds after applying defaults and checks the effective interval again after automatic estimation. Cleaning checks the local bounds after applying the eigenvalue floor and scale factors. An inverted interval or an unrepresentable recurrence denominator stops the solve. The first step checks that `2 / (δ θ)` is finite for a noncollapsed interval. When the local cleaning operator has a positive upper bound, an active polynomial requires a nonnegative lower bound and a positive upper bound after rescaling.

For midpoint θ and half-width δ with δ ≤ 10⁻¹² θ, the interval represents one eigenvalue. Maxwell adds `(b − A x) / θ` to the current iterate. Cleaning returns `−b / θ` because its polynomial approximates the inverse of the negative Laplacian. A zero cleaning operator retains the `−b` fallback. No step divides by δ in these cases.

### Tuning the Krylov solvers

Each solve stops on convergence, Arnoldi breakdown or reaching its cycle limit. For example, the following input allows at most 30 × 80 = 2,400 Arnoldi steps per Maxwell solve and 48 × 50 = 2,400 per enabled divergence correction.

```ini
GMRESRestartLength = 30
GMRESMaxRestarts = 80
DivCleaningRestartLength = 48
DivCleaningMaxRestarts = 50
```

The two budgets are independent. Changing a length alone keeps the cycle limit unchanged. A longer cycle retains more basis vectors and may increase GPU memory use. Raising only the cycle count reuses the same workspace. Each product must fit in a signed 32-bit iteration counter. The GPU Arnoldi update accepts at most 64 coefficients per step. Projection and the final solution update each traverse the destination once, accumulating terms in basis order. One term uses the scalar update. [SolverConfig.h](../src/include/SolverConfig.h) defines this limit, the defaults and the shared basis sizes.

Use `iPIC3D --check <input-file>` to inspect the effective settings and estimated memory before a run. The same keys are read on a checkpoint restart. They do not change checkpoint frequency or enable a divergence correction.

## Smoothing

`Smooth` = a applies a f + (1−a)/6 (sum of the 6 neighbours), `SmoothNiter` times, to E after each solve and to ρ_c and Ĵ before ρ̂ is formed. `a` must lie in [0, 1].

Below (2d − 3)/(2d), with d the number of directions that are not a single periodic cell (`0.5` in 3D, `0.25` in 2D), the response is negative at grid scale and those modes flip sign every pass. With an odd `SmoothNiter` they come out inverted and the run warns, so use an even value there.

On domain faces, the E smoothing keeps the values the solve imposes (E_t = 0 on conductors, and E0 on [field inflow faces](boundary-conditions.md#boundary-codes) with `ApplyInflowBcsEImage = 1`) and continues the other components evenly about the face node.

## Overlapped halo exchange

`HaloOverlap = 1` overlaps the exchanges of the Maxwell image, the ∇·E and ∇·B images, smoothing, and B and hat-moment interpolation with the computation that does not read the exchanged values. Results are the same as with `0`.

- It is meant for multi-rank runs. On one rank there is no MPI to hide, and the extra boundary-layer launches can make it slower.
- A ∇·B cleaning cycle runs the B update blocking.
- The Maxwell image overlaps on ranks with at least 3 cells along every axis that is not flat. With a flat axis (the y of an x-z run), only the image's node stage overlaps. Other ranks use the blocking exchange.

## Run guards

| Guard | Stops the run when |
|---|---|
| `SolverSourceGrowthLimit` | ‖b‖ of the Maxwell right-hand side exceeds the limit times its value in the previous cycle. Normally ‖b‖ changes by tens of percent between cycles, and up to a few times in the first cycles and on ∇·E correction cycles; a corrupted moment or field makes it jump by orders of magnitude. The first solve of a run, also after a restart, is not checked |
| `SolverStopOnNonConvergence` | A Krylov solve reaches its cycle limit without meeting its tolerance or encounters a zero pivot during Arnoldi iteration. On breakdown the solver retains the last verified iterate |

Either guard prints the reason on rank 0 and calls `MPI_Abort` before the failed result is used. No further output or checkpoint is written, including the final one, so the restart slots keep the checkpoints written before the failure. A non-finite residual stops any Krylov solve at once, whatever these keys.

## ∇·B cleaning

The ∇·E and ∇·B schedules are independent. Each requires lowercase `yes` to enable it and a positive integer interval when enabled. An enabled correction runs on multiples of its interval, including cycle zero. Restarting preserves the absolute cycle number. For example, with intervals 3 and 2, both run at cycle 6 and only ∇·B runs at cycle 8.

`divBCorrection = yes` cleans the cell B every `divBCorrectionCycle` cycles, in the B update after Faraday's law and the face treatments, before B is interpolated to the nodes. Faraday's law does not change divC2N(B) (divC2N∘curlN2C = 0), so the cleaning removes the divergence of the initial or restarted field and what the face treatments create.

1. It solves divC2N(gradN2C ψ) = divC2N(B) for ψ on the nodes. Nodes of a domain face are not unknowns. On a conductor, ψ equals the next inner node (zero normal gradient), so the wall B_n stays as Faraday's law made it. On other faces ψ = 0, so the correction has no tangential part there.
2. It subtracts gradN2C ψ from the cell B. This is the projection of B onto fields without divergence at the interior nodes, to `DivCleaningTol`. A divergence-free field is left alone and nothing filters B.

Because it keeps B_n on a conductor, the projection is orthogonal only where B does not cross the conductor. The B energy changes by −‖gradN2C ψ‖² − 2∮ψ B_n, so where the initial B crosses a wall it can rise (by a few percent in a cold test with y walls).

Use the cleaning with the [absorbing layer](boundary-conditions.md#absorbing-layer-on-open-faces) and `sal_tangential_B = 1`. With `sal_tangential_B = 0`, or without the layer on a field inflow face, those faces hold B_n at B0_n, the cleaning carries that flux into the whole box, and the code warns.

## ∇·E correction

`PoissonCorrection = yes` corrects Eⁿ at the start of every `PoissonCorrectionCycle`-th field step, before the Maxwell solve: it solves divN2C(gradC2N φ) = divN2C(E) − 4πρ_c for φ on the cells, with the smoothed ρ_c, and subtracts gradC2N φ from Eⁿ on the nodes.

Ghost cells of φ:

- On a conductor, the odd image of φ: φ = 0 on the wall, which stays an equipotential, and the correction has no tangential part there.
- On other domain faces, 0.

With these rules gradC2N is minus the transpose of divN2C in the lumped inner product with E_t = 0 on the walls. With the full source, the step is the orthogonal projection onto the E of the discrete Gauss law.

With `PoissonCorrectionExcludeOpenLayers = 1`, the source is zero in the three-cell buffers of nonperiodic particle faces with `bcPface* = 2` or `3`. The buffer width is independent of `n_layers_sal`. When the planet mask is also enabled, the solver zeros the source in the union of both regions before projecting out the null space. The potential is solved over the full domain, so interior sources can still change E in the buffers.

After the correction, the values the solve imposes are restored (see [Smoothing](#smoothing)), and Eⁿ gets the boundary of a solved E: ghost nodes are exchanged and filled, then the open-face layers are set. So for θ < 1 the E advance keeps the imposed face values.

## Solves of the ∇·E and ∇·B corrections

**Operator.** Both corrections solve with the operator of their correction, the 27-point Σ_a δ_a² μ_b² μ_c² (δ² the (1, −2, 1)/h² difference, μ² the (¼, ½, ¼) average).

**Solver.** Both corrections use FGMRES with the [cleaning restart settings](#tuning-the-krylov-solvers) and `DivCleaningTol`. The default budget allows 60 × 66 = 3,960 Arnoldi steps per correction. A correction leaves the fraction `DivCleaningTol` of the divergence it found, and a 10⁻⁶ solve costs 2 to 11 times a 10⁻³ one.

**Preconditioner.** On each rank, a Chebyshev polynomial in the rank's local operator ([`PoissonChebMaxIter`](#parameters) applications): block Jacobi, zero beyond the rank's rows, and for ∇·B also the face rows and the conductor copy. Its exact eigenvalue bounds [λ_min, λ_max] come from the 1D spectra of the averages.

For identity cleaning, FGMRES uses its Arnoldi basis directly and keeps its inclusive residual test. Only active Chebyshev or Block-Jacobi preconditioning needs a second basis. The Maxwell and cleaning solves share that allocation, sized for the larger requirement.

**Eigenvalue bounds.** With the exact λ_min of a large block (λ_max/λ_min ≈ 1.5·10⁵ for 960 × 768 cells in 2D) the polynomial barely reduces the residual. `PoissonChebEigRatio` raises the lower bound to λ_max/ratio. The polynomial then clusters the upper spectrum (residual factor ≈ 0.18 at 300, 0.03 at 100), and FGMRES resolves the modes below, including the near-null checkerboard modes of the 3D operators (about 10⁻⁶ λ_max for 63 nodes per axis). Keep `PoissonChebRescaleEigMax` at 1: at 0.95 the iterations rise about tenfold. A larger ratio, or `PoissonChebRescaleEigMin` below 1, saves iterations at tight tolerances and costs them at loose ones.

**Null spaces.** The operators are singular in two cases, and the right-hand side loses its null-space components before the solve (the gradient does not depend on them):

- *Constants:* for ∇·E with all three directions periodic (removing the mean charge, a uniform neutralising background), and for ∇·B when every face is periodic or a conductor. Between conductors, the mean of divC2N(B) is the net flux of the wall cells' B_n, which no correction can change, so a uniform ∇·B of that size remains.
- *Checkerboards* (−1)^(i_a+i_b) f(i_c), for any profile f along the third direction, of two directions that each carry the checkerboard. A direction carries it when it is periodic with an even cell count, or, for ∇·E, between two conductors with any cell count (the odd ghosts of φ). The charge density can hold them, but no E produces them through divN2C, so that part of the charge stays in the Gauss residual. divC2N(B) holds them only at round-off.

**Skipped solves.** A right-hand side at the round-off of its fields leaves nothing to clean, and the solve is skipped: ‖b‖ ≤ 10³ ε ‖B‖ (Σ_a h_a⁻²)^½ for ∇·B, and ‖b‖ ≤ 10³ ε (‖E‖² Σ_a h_a⁻² + 16π² Σ_s ‖ρ_s‖²)^½ for ∇·E.
