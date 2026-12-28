# Migrating a case to 0.8

Version 0.8 changes how a case is written. A case now has three parts. `Physics` describes the physics with parameters only. `Configuration` gives the numerics per field: schemes, solvers, boundary conditions, initial values and the algorithm. `Simulation(model, config; ...)` binds them and holds the fields and the run log. Fields are read from the simulation (`sim[:U]`), not from the model.

## What 0.8 changes

- One way to write a case: `Physics` (a description), `Configuration` (numerics per field), `Simulation` (fields, run log), `run!(sim)`. A second `run!(sim)` continues; `initial = FromSimulation(sim)` starts a new case from a finished one.
- One name per thing: flows and materials (`Incompressible()`, `Newtonian(nu=...)`, `IdealGas(...)`, `ConductingSolid(...)`) replace `Fluid{...}` and `Solid{...}`; models are given plainly (`KOmegaSST()`, `SensibleEnthalpy()`), with ASCII keywords.
- The algorithm is named in the `Configuration` (`SIMPLE()`, `PISO()`, `CSIMPLEC()`, `Godunov(...)`, ...) with its options; it is chosen from the physics when omitted.
- Boundary conditions, initial values and periodic pairs are given unbound, per field; `initial` takes numbers, vectors, functions of the position, `Box`, `Sphere`, `PotentialFlow()`.
- The backend is the mesh's; `Hardware` and `activate_multithread` are removed.
- Run length, time step and output are run settings: `Simulation(model, config; time, output, monitors)`, with `time = Steady(iterations=n)` or `Transient(scheme; dt, end_time)`, the only place that says how the case advances; monitors by field name (`FieldAverage(:U)`, `Probe(:p, x)`, `Forces(:wall)`).
- Results: `sim[:U]`, `sim.log`, `forces(sim, :wall)`, `surface_average(sim, :p, :outlet)`; field files in `results/`, monitor files in `postProcessing/`.
- Physical inputs may carry units (`using Unitful`); `strict_units=true` requires them.
- The momentum equation always carries the full viscous stress, and the viscous work of the enthalpy equation is the work of that stress.
- Every 0.7 form removed raises an error naming its replacement.

`scripts/migrate_0.8.jl` applies most of the table below to a 0.7 script:

```
julia scripts/migrate_0.8.jl case.jl...
```

Each file is rewritten in place. The forms the script cannot rewrite are printed as `HAND file:line ...`, with the row of this page to apply by hand. Check each file by running it after the rewrite. Every 0.7 form removed in 0.8 raises an error that names its replacement.

## Backend

| 0.7 | 0.8 |
|---|---|
| `activate_multithread(backend)` | removed: the CPU backend uses the threads Julia was started with; for NUMA first touch give `backend = CPU(static=true)` to `Simulation`; MPI ranks take one BLAS thread each |
| `hardware = Hardware(backend=b, workgroup=w)` | removed: the mesh's backend is used (`adapt(b, mesh)`); give `workgroup=w` to `Simulation` |
| `Configuration(..., hardware=hardware)` | removed |

## Physics

| 0.7 | 0.8 |
|---|---|
| `fluid = Fluid{Incompressible}(nu=ν)` | `flow = Incompressible(), material = Newtonian(nu=ν)` |
| `fluid = Fluid{WeaklyCompressible}(nu=ν, cp=c, gamma=γ, Pr=Pr)` | `flow = WeaklyCompressible(), material = IdealGas(nu=ν, cp=c, gamma=γ, kappa=PrandtlNumber(Pr))` |
| `Fluid{Compressible}(...)`, `Fluid{SupersonicFlow}(...)` | `flow = Compressible()` with `material = IdealGas(...)`; a supersonic case takes `energy = TotalEnergy()` and `algorithm = Godunov(...)` |
| `nu = Viscosity{SutherlandViscosity}(mu_ref, T_ref, S)` | `IdealGas(mu = Sutherland(mu_ref=..., T_ref=..., S=...), ...)` |
| `nu = Viscosity{ConstantViscosity}(nu=ν)` | `IdealGas(nu = ν, ...)` |
| `fluid = Fluid{Multiphase}(model=VOF(sigma, cAlpha), phases=(Phase(rho, mu), Phase(...)), gravity=Gravity(g))` | `flow = VOF(gravity=g), material = TwoPhaseMixture(tracked=:phase1, sigma=σ, phase1=Newtonian(rho=..., mu=...), phase2=Newtonian(...))`, with `algorithm = VOFPISO(cAlpha=...)` |
| drift-flux multiphase | `flow = DriftFlux(diameter=d, gravity=g)` with a `TwoPhaseMixture` and `algorithm = DriftFluxPISO()` |
| `fluid = Fluid{Incompressible_MRF}(nu, refFrames=RotatingFrames2D(...))` | `flow = Incompressible(), material = Newtonian(nu=ν), sources = (U = (RotatingZone(:zone; omega, axis, origin),),)` after `add_cellgroup!(mesh, :zone, Circle(centre, radius))` (`Cylinder` in 3D), with any pressure-based algorithm but `VOFPISO` and `DriftFluxPISO` |
| `momentum = Momentum{EFM}(σ, β, θm, gravity)` | `flow = EFM(sigma=σ, beta=β, theta_m=θm, gravity=g)` with `material = Newtonian(...)` |
| `solid = Solid{Uniform}(k=κ, cp=c, rho=ρ)`, `Solid{NonUniform}(...)` | `material = ConductingSolid(rho=ρ, cp=c, kappa=κ)`; each a number or a law of `T` (`Polynomial`, `Tabulated`, ...), `kappa` also `Orthotropic(kx, ky, kz; axes)`. All three are required |
| `MaterialCoefficients`, `material_coefficients(Aluminium())` (`Steel()`, `Copper()`) | `ConductingSolid(; rho=ρ, cryogenic_properties(:aluminium)...)` (`:steel`, `:copper`): the same fits as laws `cp` and `kappa` |
| the conductivity `k`, `kf` of a solid | `kappa`, `kappaf`, as its keyword |
| heat of a turbulent flow with the laminar Prandtl number, `(ν + ν_t)/Pr` | `ν/Pr + ν_t/Pr_t`, `energy = SensibleEnthalpy(Tref=..., Pr_t=0.85)`, and the thermal log law at walls with a wall function: heat fluxes change |
| `ConductingSolid`'s face field `rDf` (1/κ), read by a custom conduction solver | `kappaf`: `HeatConduction` assembles `∇·(κ∇T)`; 0.7 assembled `∇·(κ⁻¹∇T)`, which changes transient results with κ ≠ 1 |
| `IdealGas(kappa = κ)` | `IdealGas(kappa = PrandtlNumber(Pr))`; give `R` instead of `gamma` when `cp` is a law |
| `update_mixture_properties!(...)`, `blend_properties!(...)` in a custom multiphase solver | `update_models!(solver, AfterPhase())`: the `TwoPhaseMixture` sets `rho`, `rhof`, `nu`, `nuf` from `alpha` |
| `turbulence = RANS{Laminar}()` | omit `turbulence` |
| `turbulence = RANS{KOmegaSST}(walls=(:wall,))` | `turbulence = KOmegaSST()`: the wall patches are those with `Wall(...)` for `U` (a no-slip `Dirichlet` becomes `Wall`); `κ=` is replaced by `gamma1=` and `gamma2=`, `β/β⁺ - σω κ²/√β⁺` of each set |
| `RANS{KOmega}()`, `LES{Smagorinsky}()`, `LES{WALE}()` ... | `KOmega()`, `Smagorinsky()`, `WALE()` ... |
| `energy = Energy{Isothermal}()` | omit `energy` |
| `energy = Energy{SensibleEnthalpy}(Tref=T0)` | `energy = SensibleEnthalpy(Tref=T0)` |
| `energy = Energy{Conduction}()` | `energy = Conduction()` |

## Boundary conditions

| 0.7 | 0.8 |
|---|---|
| `BCs = assign(region=mesh, (U = [...], p = [...]))` | `BCs = (U = [...], p = [...])`: `Simulation` binds them |
| `construct_periodic(mesh, backend, :a, :b)` | `Periodic(:a, :b)` in the list of each field, with `axis=(0, 0, 1)` for the cuts of a sector; `connect(mesh, [(:a, :b)])` for operators used outside a simulation |
| `he = [FixedTemperature(:p, T=T0, Enthalpy(cp=c, Tref=T1)), ...]` | `T = [Dirichlet(:p, T0), ...]`: the energy equation takes its conditions, schemes and solver under `T`, and any condition of a scalar |
| `RotatingWall(:p, rpm=n, centre=c, axis=a)` | `RotatingWall(:p, omega=ω, origin=c, axis=a)`, `ω` in rad/s |
| `XCALibre.Discretise.@define_boundary MyBC Laplacian{Linear} begin ... end`, one body per operator and scheme | one law for every operator and scheme, `@maths XCALibre.boundary_law((; value)::MyBC) = Value(value)` (or `Gradient`, `Mixed`, ...), whose signature names what it uses at the face: parameters, fields, `normal`, `centre`, `delta`, `time` ([Boundary conditions](contributor_guide.md#Boundary-conditions), `docs/templates/bc_template.jl`) |
| a network inlet as `DirichletFunction(:inlet, f)`, `f <: XCALibreUserFunctor` holding input and output arrays sized from the mesh | a boundary condition of its own with `fields(bc, patch)` (storage from `face_array(patch)`), `@maths prepare!((; X, Ux, network)::MyInlet) = ...` (the network on the whole patch) and `@maths boundary_law((; Ux)::MyInlet) = Value(SVector(Ux, 0, 0))`: `examples/2D_BFS_neural_network.jl` |

## Numerics

| 0.7 | 0.8 |
|---|---|
| `Schemes(divergence=Linear, gradient=Gauss)` | `Schemes(divergence=Linear(), gradient=Gauss())`: schemes are instances |
| `alpha` of a two-phase flow convected with the van Leer scheme, whatever `schemes.alpha.divergence` said | the scheme of the case, `alpha = Schemes(divergence=...)`; left out, `Bounded(TVD(VanLeer()))`. Remove a `divergence` that 0.7 ignored |
| `h = Schemes(divergence=Linear)` of a film, replaced by `LUST` | `Linear()` is used as given; left out, `LUST()` |
| a keyword left out of `Schemes` | the default of the algorithm for that field where it has one ([Specifying schemes](@ref)), else that of `Schemes()` |
| `Schemes(limiter=FaceBased(mesh))` | `Schemes(limiter=FaceBased())`; `limiter=nothing` is `NoLimiter()`; `laplacian=Linear` is `Corrected()` |
| `BoundedUpwind()`, `LimitedLinearUpwind()` | `Bounded(Upwind())`, `Limited(LinearUpwind())` |
| `mdotf` of an incompressible or two-phase flow, a volume flux; `rhoPhi` of a two-phase flow | `phif` is the volume flux and `mdotf` the mass flux of every flow, in m³/s and kg/s |
| `Divergence{Upwind}(mdotf, φ)` in an equation of your own | `Divergence(phif, φ)` with the scheme the case gives for `φ`, or `Divergence(phif, φ; scheme=Upwind())` |
| `(Time{Euler}(φ) + Divergence{Upwind}(mdotf, φ) - Laplacian{Linear}(D, φ) == Source(S)) → ScalarEquation(φ, BCs.φ)`, `discretise!`, `apply_boundary_conditions!`, `solve_system!` | `solve!(Time(φ) + Divergence(phif, φ) - Laplacian(D, φ) == S)` in a function marked `@maths` ([Models and algorithms of your own](@ref)) |
| internal names such as `discretise!` or `halo_exchange!` after `using XCALibre` | `using XCALibre.Discretise: discretise!`, from the module that defines the name |
| `solvers = (he = SolverSetup(..., limit=(Tmin, Tmax)),)` | `energy = SensibleEnthalpy(Tref=..., T_limits=(Tmin, Tmax))` |
| `Schemes(time=Euler)` for each field | `time = Transient(Euler(); dt, end_time)`, one time scheme for the case. In 0.7 a field whose `Schemes` gave no `time` ran steady in a transient case |
| `Schemes(time=CrankNicolson(ψ))` | `Transient(CrankNicolson(); ...)` (undamped) or, damped, `GeneralizedAlpha(ρ∞)` with `ρ∞ < 1`, `BDF2()` |
| `schemes = (..., flux=HLLC(), reconstruction=MUSCL{VanLeer}(), time_stepping=RK2())` | `algorithm = Godunov(flux=HLLC(), reconstruction=MUSCL(VanLeer()))` with `time = Transient(RK2(); dt, end_time)` |
| `Schemes(...)`, `SolverSetup(...)` for the only field of a solid | `schemes = (T = Schemes(...),)`, `solvers = (T = SolverSetup(...),)` |
| `run!(model, config; ncorrectors=n, pref=p, inner_loops=m)` | `Configuration(algorithm = PISO(ncorrectors=n, pref=p, inner_loops=m))`; also `SIMPLE`, `CSIMPLE`, `CPISO`, `VOFPISO`, `DriftFluxPISO`, `FilmPISO` |
| `run!(model, config; consistent=true)` | `algorithm = CSIMPLEC()` (or `SIMPLEC()`) |
| `algorithm = SIMPLE_MRF()` | `SIMPLE()` or none: a `RotatingZone` source works in `SIMPLE`, `PISO`, `CSIMPLE` and `CPISO` |
| `SolverSetup(solver, preconditioner, convergence=1e-7, relax, rtol, atol)` | `SolverSetup(; preconditioner, relax, rtol, atol)`: `solver` and `preconditioner` default to what suits the equation (`Cg()` with `AMG()` for the pressure of an incompressible flow, `Bicgstab()` with `Jacobi()` for a convected quantity); the residual that ends a run is `Steady(stop_when=Converged(1e-7; p=1e-5))` |
| `solvers = (p = SolverSetup(..., limit=(pmin, pmax)),)` | `algorithm = CSIMPLE(p_limits=(pmin, pmax))` (`CSIMPLEC`, `CPISO`) |
| an entry of `schemes` or `solvers` for a field the case does not solve | an error naming it; `default = Schemes(...)` and `default = SolverSetup(...)` serve every field without an entry |
| `Configuration(solvers, schemes, runtime, hardware, boundaries, postprocess)` | `Configuration(; solvers, schemes, boundaries, initial, algorithm)` |

## Models and algorithms of your own

A model, algorithm or monitor is a struct of parameters and functions marked [`@maths`](@ref) that hold its equations. The framework allocates its fields, binds its equations and keeps gradients, face values and ghost cells current. A scalar carried by the flow in 0.7:

```julia
phi_eqn = (Time{Euler}(phi) + Divergence{Upwind}(mdotf, phi) - Laplacian{Linear}(Df, phi) == Source(zero_field)) → ScalarEquation(phi, boundaries.phi)
# in each iteration
interpolate!(Df, D, config)
discretise!(phi_eqn, phi, config)
apply_boundary_conditions!(phi_eqn, boundaries.phi, nothing, time, config)
solve_system!(phi_eqn, solvers.phi, phi, nothing, config)
```

and in 0.8, used as `Physics(...; models=(Carried(1e-3),))`:

```julia
import XCALibre.ModelFramework: fields, update!

struct Carried{T} <: AbstractModel
    D::T
end
fields(::Carried) = (phi=FieldSpec(ScalarField),)
@maths update!((; phi, phif, D)::Carried) = solve!(Time(phi) + Divergence(phif, phi) - Laplacian(D, phi) == 0)
```

| 0.7 | 0.8 |
|---|---|
| `initialise(model, ...)`, `turbulence!(model, ...)` of a turbulence model, with its state struct | `fields(model)`, `update!(model)`, `derived!(model)`: [A model written as its equations](@ref) |
| `grad!(∇φ, φf, φ, BCs, time, config)`, `interpolate!(φf, φ, config)`, `div!(...)`, `correct_boundaries!(...)` | `grad(φ)`, `div(ϕ)`; a cell field in a face formula is taken at the faces. Nothing is called to refresh them |
| a loop or kernel that writes `φ.values` | a formula, `φ .= ...`, or a loop, `@cells i begin φ[i] = ... end`, in an `@maths` function; code that writes the array by other means calls `wrote!(φ)` after it: [How values stay current](@ref) |
| a solver function with its own time loop | an `AbstractAlgorithm` with `iterate!`, one outer pass: [Implementing new algorithms](@ref) |
| a function that computes a quantity after the run | an `AbstractMonitor` with `measure`: [Implementing new monitors](@ref) |

`docs/templates/` has a file to copy for each.

## Running

| 0.7 | 0.8 |
|---|---|
| `Runtime(iterations=n, time_step=dt, write_interval=w)` | `time = Steady(iterations=n)` or `Transient(; dt, iterations=n)` with `Simulation(...; time, output = Output(every = Iterations(w)))`; `output = nothing` writes nothing |
| `AdaptiveTimeStepping(...)` | `Transient(dt = Adaptive(initial=dt0, max_courant=Co), end_time=t)` |
| `LocalTimeStepping(...)`, `LocalTimeStepping(maxCo=..., startCo=...)` | `algorithm = Godunov(pseudo_time=LocalTimeStepping(max_courant=..., start_courant=...))` with `time = Steady(iterations=n)` |
| `run!(model, config; outer_loops=n)` | `Transient(; dt, end_time, outer_loops=n)` |
| `residuals = run!(model, config)` | `sim = run!(Simulation(model, config; time, output, workgroup))` |
| `simple!(model, config)`, `piso!`, `cpiso!`, `csimple!`, `laplace!`, `godunov!`, `multiphase!`, `filmModel!` | `run!(Simulation(model, config; ...))` with the algorithm in `Configuration` |
| several runs writing into one directory | `Simulation(...; overwrite = true)`; a new run refuses to write over a previous run's results |
| `initialise!(model.momentum.U, v)` | `Configuration(initial = (U = v, p = 0.0, ...))`; a value is a number, a vector, a function of the cell centre `x -> ...`, `Box(lo, hi; inside, outside)`, `Sphere(...)` or `PotentialFlow()` for `U`. Unlisted fields start at zero |
| `initialise!(mesh, φ, (x, y, z) -> f(x, y))` | `initial = (φ = x -> f(x[1], x[2]),)`: the function takes the cell centre as one vector; a vector field's function returns a vector |
| `model.momentum.p.values .= ...` before the run | an initial value, as above |
| `initialise!(model.energy.T, T0)` | `initial = (T = T0,)`: the energy model fills the enthalpy |
| `setField_Box!(mesh=m, field=f, value=v, min_corner=a, max_corner=b)` | `initial = (alpha = Box(a, b; inside=v),)`; `setField_Circle2D!`, `setField_Sphere3D!` become `Sphere(centre, radius; inside=v)` |
| `potential_flow!(model, config; ncorrectors=n)` | `initial = (U = PotentialFlow(ncorrectors=n),)` |
| `change(model, :time, Transient())` after a steady run | the same `Physics` with `initial = FromSimulation(steady)` in the `Configuration` and `time = Transient(...)` |
| `postprocess = [FieldAverage(model.momentum.U; start=t)]` | `Simulation(...; monitors = (FieldAverage(:U; start=AtTime(t)),))`; also `FieldRMS(:U)`, `ReynoldsStress(:U)`, `Qcriterion(:U)` |
| `Probe(model.momentum.U, mesh; location=x, name=n)` | `Probe(:U, (x, y, z); name=n)` in `monitors` |
| `run!(model, config; forces=(patches=[:p], interval=n))` (Godunov) | `monitors = (Forces(:p; every = Iterations(n)),)`, series in `postProcessing/forces_p.csv` |

## Results

| 0.7 | 0.8 |
|---|---|
| `model.momentum.U`, `model.turbulence.k`, `model.energy.T` after the run | `sim[:U]`, `sim[:k]`, `sim[:T]` |
| `(; U, p) = model.momentum` | `U, p = sim[:U], sim[:p]` |
| `residuals.Ux`, `residuals.p` | `sim.log.Ux.initial_residual`, `sim.log.p.initial_residual`. The log has the solved fields by name (`p_rgh` in VOF, `T` for energy, no `Uz` in 2D); a series ends at convergence; an equation solved several times per step records its first solve |
| Godunov `rho_rel`, `rhoU_rel`, `rhoE_rel` | removed: `sim.log.rho.initial_residual` and friends, the change over one step relative to the quantity |
| `boundary_average(:p, φ, BCs.φ, config)` | `surface_average(sim, :φ, :p)`, weighted by face area |
| `pressure_force(:p, p, rho)`, `viscous_force(:p, U, rho, ν, νt, U_BCs)` | `forces(sim, :p)` with `.pressure`, `.viscous`, `.moment`; or the `Forces(:p)` monitor |
| `wall_shear_stress(:p, model, config)` | `wall_shear_stress(sim, :p)`: a `PatchField` of the traction with `values` and the mesh face range `faces` |
| `stress_tensor(U, ν, νt, config)` | removed: form `-ν_eff (∇U + ∇Uᵀ)` from a gradient of `sim[:U]` if needed |
| `owned_cells(v, mesh)` | `owned(mesh, v)` or `owned(region, φ)` |
| `volume_integral(φ, config)`, `volume_average(φ, config)` | `volume_integral(sim, :φ)`, `volume_average(sim, :φ)` |
| `model.turbulence isa Laminar` | `sim.region.models.turbulence` |
| `Output(format=OpenFOAM())` writes ASCII 3D fields | binary OpenFOAM (`format binary`), 2D meshes one cell thick, with `phi` and `uniform/time`; read it back with `initial = FromFile(dir)` or `restart = <iteration or time>` |
| the MRF solver's polar output `Up` and zone `mask` | `monitors = (CylindricalVelocity(:U; axis, origin),)` writes `Up` (`sim[:Up]`); the cell groups are the binary VTK cell array `cellgroup` and OpenFOAM `cellZones` |
| `get_mesh_name(file)`, `output_directory(dir, script)` | removed: `Simulation(...; directory = dir)` writes the results there |
| partition files (`rank_<r>.xdm`) written before 0.8.3 | regenerate them with `partition_mesh` (the file carries the cell and face groups); loading an older one is an error that says so |
| series headers `time,Fpx,...` | `time [s],Fpx [N],...` (a steady run's `time` has no unit): drop the ` [unit]` to read a column by name |
