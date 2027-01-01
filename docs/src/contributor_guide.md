# Contributor Guide
*Guidelines and practical information for contributing to XCALibre.jl*

## Introduction

XCALibre.jl began as a 1D diffusion code written to explore the Julia language, and was meant to be shared, to help students understand the Finite Volume Method and the implementation details that underpin CFD. That purpose remains, although it is now a more complete CFD package used by researchers and students to test new ideas. We welcome code contributions; a few guidelines help us grow the package in a sustainable manner. The [API reference](reference.md) lists every documented function.

## Some guidelines

### Code style

* Follow the [style guide](https://docs.julialang.org/en/v1/manual/style-guide/) recommended in the official Julia documentation, with camel case for types, `MyType`, and lower case with underscores for functions.
* Function names are easy to read, `calculate_flux` rather than `calf`. Unicode symbols are welcome for internal variables, not in top-level or user-facing names.
* Avoid one-liners that are hard to reason about: aim for a balance between succinctness and clarity.
* Every layer, the framework included, is written as the maths it implements: a function is one concept, named as the maths names it, and composes the generic operations of the layer below.
* Each concern has one home that offers its operations ([Module organisation](@ref)). Other code composes them; a missing operation is added to its home, with its contract test.
* A name that joins two concepts is written as their composition (`dev2(G')`, not a `dev2_transpose`); a formula lives in one place; a name that spells out a case (`_internal`, `_boundary_kernel!`) asks for one generic operation that dispatches on the kind.

### Contributions

* Please open a PR against our `main` branch for top level functionality that builds on existing code, e.g. a new turbulence model or a new boundary condition. For contributions that may require code reorganisation please get in touch first (open an issue), to ensure this aligns with any planned changes.
* Ideally, all contributions include basic documentation and tests ([Checking your work](@ref)).
* If you have expertise in MPI or multi-GPU implementation and wish to get involved, please get in touch.
* Do not edit `CHANGELOG.md`. Add one file per PR, `changelog/unreleased/<branch-name>.md`, with one line per entry starting with its category (`added`, `changed`, `fixed`, `breaking`, `deprecated`, `removed`), e.g. `* fixed: ...`. The PR link is added at release time, and small changes users would not notice need no entry (`changelog/README.md`).

## A model written as its equations

Models, algorithms, monitors, components and equations of your own are written in one form: a struct with the parameters, `fields` with what it owns, and functions marked [`@maths`](@ref) with its equations. This is Wilcox's k-ω model, complete:

```math
\frac{\partial \rho k}{\partial t} + \nabla\cdot(\dot{m}k) - \nabla\cdot(\rho(\nu + \sigma_k\nu_t)\nabla k) + \rho\beta^+\omega k = \rho\nu_t S^2, \qquad
\frac{\partial \rho\omega}{\partial t} + \nabla\cdot(\dot{m}\omega) - \nabla\cdot(\rho(\nu + \sigma\nu_t)\nabla\omega) + \rho\beta\omega^2 = \rho\alpha S^2, \qquad \nu_t = \frac{k}{\omega}
```

```julia
using XCALibre, LinearAlgebra
import XCALibre.ModelFramework: fields, update!, derived!

@kwdef struct FormulaKOmega{T} <: AbstractRANSModel
    β⁺::T = 0.09
    α::T = 0.52
    β::T = 0.072
    σₖ::T = 0.5
    σ::T = 0.5
end

fields(::FormulaKOmega) = (
    k = FieldSpec(ScalarField; units=SI.specific_energy, bounds=NeighbourAverage()),
    omega = FieldSpec(ScalarField; units=SI.frequency, bounds=NeighbourAverage()),
    nut = FieldSpec(ScalarField; units=SI.kinematic_viscosity, solved=false),
    nutf = face_values(FaceScalarField, :nut; units=SI.kinematic_viscosity),
)

@maths function update!((; k, omega, nut, U, rho, nu, mdotf, β⁺, α, β, σₖ, σ)::FormulaKOmega)
    S² = 2*magsqr(symm(grad(U)))
    solve!(Time(rho, omega) + Divergence(mdotf, omega) - Laplacian(rho*(nu + σ*nut), omega) + Si(rho*β*omega, omega) == rho*α*S²)
    solve!(Time(rho, k) + Divergence(mdotf, k) - Laplacian(rho*(nu + σₖ*nut), k) + Si(rho*β⁺*omega, k) == Production(rho, nut*S²))
end
@maths derived!((; k, omega, nut)::FormulaKOmega) = nut .= k/omega
```

It is used as a built-in model is, `Physics(...; turbulence=FormulaKOmega())`, and runs on CPUs, GPUs and many ranks. Four rules explain it:

- **The signature names what the function uses**: the fields and parameters of the model, and any field of the region, here the velocity `U`, the density `rho`, the viscosity `nu` and the mass flux `mdotf` ([What it reads](@ref)).
- **`=` names a formula.** `S²` is not an array but the formula itself: wherever it is read it has the values of the present fields. The source of `k` above is that of the new `omega`, solved the line before.
- **`.=` stores.** `nut .= k/omega` writes the values of the formula into the field `nut`, which keeps them until the next `.=`.
- **Equations are written as they are**, and solved with `solve!`. Schemes, boundary conditions, linear solver and relaxation are those the case gives for the unknown.

Nothing is refreshed by hand. There is no call that updates a gradient, interpolates to the faces, applies boundary conditions or exchanges ghost cells: `grad(U)` is the gradient of the present `U`, `rho*(nu + σ*nut)` is taken at the faces because a `Laplacian` reads it there, with the wall function of `nut` on the walls.

### Formulas or loops

Formulas are the house style. In `src/`, models, algorithms and monitors are formulas, and a loop needs a reason in one line, `# loop: ...`, on the line above it; `check_conventions` asks for it. A formula that gets long or has branches becomes a small function of numbers used with a dot, as `strain_limiter.(S2, k, omega, y, nu, beta_plus)` in `RANS_kOmegaSST.jl`.

In your own code use the form you think in. `@cells` and `@faces` are loops over the cells and the faces, each one kernel on the device of the mesh. They suit a pass that gives several results at once, an iteration within a cell, and a calculation that is easier to follow step by step. This is the `update!` above with loops, which gives the same fields (`docs/templates/k_omega_both_ways.jl` has both):

```julia
@maths function update!((; k, omega, nut, U, rho, nu, mdotf, β⁺, α, β, σₖ, σ)::LoopKOmega)
    Γ, destruction, P_ω, P_k = similar(mdotf), similar(k), similar(k), similar(k)
    @cells i begin
        S = symm(grad(U)[i])
        S² = 2*sum(abs2, S)
        P_ω[i] = rho[i]*α*S²
        P_k[i] = nut[i]*S²
        destruction[i] = rho[i]*β*omega[i]
    end
    @faces f begin
        Γ[f] = rho[f]*(nu[f] + σ*nut[f])
    end
    solve!(Time(rho, omega) + Divergence(mdotf, omega) - Laplacian(Γ, omega) + Si(destruction, omega) == P_ω)
    @cells i begin
        destruction[i] = rho[i]*β⁺*omega[i]
    end
    @faces f begin
        Γ[f] = rho[f]*(nu[f] + σₖ*nut[f])
    end
    solve!(Time(rho, k) + Divergence(mdotf, k) - Laplacian(Γ, k) + Si(destruction, k) == Production(rho, P_k))
end
```

- `x[i]` is the value at the index of the loop of a field, a formula or an operator (`grad(U)[i]`); on a face it is that of the two cells and the boundary conditions, so `nut[f]` has the wall function.
- `φ[i] = ...` stores in a field of the signature or one made with `similar`. `s += ...` adds to a number or vector `s` set before the loop, over all ranks. `@faces f ∈ :outlet begin ... end` runs over a patch.
- What a loop stores are numbers. They do not follow the fields as a formula does: `destruction` above is stored again once `omega` has been solved.

Both forms are bound, run, restarted and tested the same way, `test_model(LoopKOmega(), case)`.

### Formulas

Arithmetic, comparisons and the usual functions act on the values at each cell or face and need no dot: `+ - * / ^ ⋅ ×`, `sqrt`, `cbrt`, `exp`, `log`, `abs`, `abs2`, `sin`, `cos`, `tan`, `tanh`, `min`, `max`, `clamp`, `sign`, `inv`, `ifelse`, `norm`, `normalize`, `magsqr`, `tr`, `det`, `symm`, `skew`, `dev`, `dev2`, `tangential` and the transpose `G'`. Your own function of numbers takes a dot, `blended.(F1, a, b)`; it may return a tuple, stored in several fields at once, `(U, p, T) .= primitive.(...)`.

Numbers are taken in the precision of the fields, so a `Float32` run stays one. `false` stands for a term that is not there: added, it changes nothing, and its products are `false` too. Plain Julia is written with a `$`: `$(SVector(1.0, 0, 0))`, `$(vec(network(X)))`; the condition of an `if` or a `while` is plain Julia as it is.

A formula is evaluated again each time it is read. These keep values:

- `stored(x)`: the formula `x` with its values in a field, for one read many times. It still follows the present fields.
- `F1 = similar(k); F1 .= ...`: a work field, whose values stay as they are until the next `.=`. Use it where the maths asks for the value of a certain moment, such as the blending function of the pass before.
- `once(f, args...)`: `f(args...)` computed at the first call and kept: a table, the workspace of a library.

### Operators

An operator reads whole fields. Its result is made when it is first read, kept, and made again only when something it was made from changed.

| Written | Is |
|:--------|:---|
| `grad(φ)` | ``\nabla\phi`` in the cells, `G[a, b] = ∂U_a/∂x_b` of a vector, with the gradient scheme and limiter of `φ`; `limited=false` without the limiter, `like=p` with the schemes of `p`, `cells_only=true` where nothing gives the values on the boundary, `less=b` for ``\nabla p - b`` ([Implementing new algorithms](@ref)) |
| `div(F)` | ``\nabla\cdot F`` of a flux or of vectors on the faces, or of their formula, evaluated once for each face; that of a velocity is `div(flux(U))` |
| `flux(u)` | the flux through each face, `u⋅S`, relative to the frame in a rotating zone |
| `flux(equation)` | the flux of the solution of an equation just solved, as its matrix balances it |
| `convected(φ, ϕ)` | `φ` at the faces as the flux `ϕ` carries it, by the convection scheme of `φ` |
| `upwind(φ, ϕ)` | `φ` of the cell the flux `ϕ` comes from |
| `mean(φ; scheme, boundary, conditions)` | `φ` at the faces, the mean of its two cells (a time average is a monitor): `Linear()`, `SkewCorrected()`, `Midpoint()`, `Harmonic()`, `Weighted(w)`, `Smallest()` |
| `normal_gradient(φ)` | ``\partial\phi/\partial n`` at the faces; `like=p` with the scheme of `p` |
| `at_faces(x)` | a formula at the faces, for an operator that takes it as it is |
| `traction(ViscousStress(μ, U))` | the viscous stress ``\tau\cdot n`` at the faces |
| `reconstruct(F)` | the cell vectors that fit normal components `F` at the faces best |
| `driving_force(F, p)` | the part of a force on the faces that acts with the pressure `p`, balanced with it on any mesh |
| `ddt(φ)`, `old(φ)` | ``\partial\phi/\partial t`` by the time scheme of the run, and `φ` at the start of the time step |
| `distance_to_walls(U)` | the distance to the nearest wall |
| `by_condition(rule, φ; inside)` | a number for each face from the boundary condition of `φ` there |
| `given_sources(name, φ)` | the sources a case gives under a name that is no unknown |
| `at_nodes(φ)`, `diffusive_flux(φ)` | the values at the nodes, and what diffusion carries through the faces |
| `maximum(φ)`, `minimum(φ)`, `volume_integral(φ)`, `volume_average(φ)` | one number, over every rank |
| `surface_integral(φ, patch)`, `surface_average(φ, patch)` | the same over a patch; `weight=MassFlux()` weighs by the mass flux |

A cell field read together with face values, or inside an operator that acts on the faces, is taken at the faces with its boundary conditions. A formula of the faces stored in a cell field is an error that says what to take of it (`div`, `reconstruct` or `grad`).

### The first reading

When the simulation is built, each function marked `@maths` is read once. This first reading makes the equations, operators, old levels and work fields that it names and computes nothing, so a name that does not exist, a scalar stored in a vector field or an equation without a solver is an error before the run starts. Three consequences:

- A function you call for its effect ends in `!` and stands alone on its line, `trace!(beam, params, time)`. In the first reading it is skipped, unless it is itself marked `@maths`: then it is read too.
- A function you call for a value is run in the first reading as well, on fields that hold no result yet: keep it free of side effects.
- An `if` is read along the branch it takes then. Let it depend on parameters. Name an old value outside the `if`, `φ₀ = old(φ)`: one met first during the run is an error, and an equation met first during the run is not in the log.

### How values stay current

Each field counts how often it was written. A gradient, a divergence, the values at the boundary faces or a `stored` formula remember the counts of all they were made from, and are made again where they are read after one of these changed. `.=`, `solve!`, the loops and every operation of the framework count their writes, and a field given to a function that stands alone counts as written by it. So does any field of a component whose `update!` is not marked `@maths`, and every field between two runs or steps, `run!(sim)` and `step!(sim)`.

One case is left to you: code that writes into the arrays of a field by other means during a step, `copyto!(T.values, table)`, says so with `wrote!(T)`, or `wrote!(T; ghosts=false)` where the ghost cells of a distributed mesh do not hold the new values yet. A missing `wrote!` leaves a stale value, which the check mode finds ([Checking your work](@ref)).

### Schemes are the user's

A model or algorithm never chooses a scheme for good. `Divergence(mdotf, k)`, `Laplacian(Γ, k)`, `grad(k)`, `convected(k, mdotf)` and `normal_gradient(k)` take the scheme, limiter and correction that the case gives for `k` in its `Schemes`. Where a field needs another default than that of `Schemes()`, the model or algorithm that solves it declares one, `default_schemes(::VOFPISO) = (alpha=Schemes(divergence=Bounded(TVD(VanLeer()))),)`. What the case gives for `alpha` is taken; what it leaves out, all of it or one of its schemes, is this default, which also comes before the `default` entry of the case. `mean` and `upwind` name a scheme because the maths does: a harmonic mean of two conductivities in series, an upwind thickness of a film.

## Implementing new models

A model is a subtype of `AbstractModel` (`AbstractRANSModel` and `AbstractLESModel` for turbulence). Its parameters, fields and equations are described here; `?AbstractModel` lists the contract.

### Parameters

The struct holds numbers and other plain data: no fields, no mesh. `@kwdef` gives it keywords and defaults. Its numbers are converted to the precision of the run. `units(::Type{<:MyModel})` gives the dimensions of the parameters that have one, `(D=SI.kinematic_viscosity,)`, so that a case may give them with units; `SI` holds the named dimensions, and `*`, `/` and `^` combine them.

### Fields it owns

`fields(model)` names them. The simulation allocates them, gives them boundary conditions, old time levels, output and checkpoints.

- `FieldSpec(F; solved=true, bounds=nothing, output, predicted=true, units=nothing, range=nothing, of=nothing, restart=false)`: a field of type `F`. A solved field needs boundary conditions, a solver and schemes in the case, under its name. A derived one (`solved=false`) follows from others. `bounds` keeps an unknown admissible after each solve.
- `work_field(F; units)`: a derived field that is not written with the results. `restart=true` marks one whose last value the next step reads.
- `face_values(F, :nut)`: the values of `nut` at the faces, under a name that boundary conditions and results can use. The framework keeps them current.
- `ScalarSpec(start)`: a number kept from step to step and in checkpoints. It is stored with `.=` as a field is, and `old(T)` is its value at the start of the time step.
- `PatchFieldSpec(patch)`: a value for each face of a patch.

Two models may not own the same name: `Scoped(:water, model; reads=(:U,))` renames what a model owns (`k` becomes `k_water`) and what it reads of the names in `reads`. Its code, and the boundary conditions and sources of its fields, keep the local names.

### What it reads

A name in a signature is looked up in this order: the fields of the component; its parameters (one that is `nothing` is skipped); the fields of the region (table below); `Δt` and `time`; the geometry; the parameters of the flow, the material, the energy and the turbulence model (`gravity`, `Tref`, `sigma`, `Pr_t`). The geometry is `centre` and `volume` of the cells, `centre`, `normal`, `area` and `delta` (the distance between the two cells) of the faces, and `cell_length`, `V^(1/d)` or the length in the plane of a one-cell-thick mesh, which an LES model reads as `filter_width`. `flow`, `material`, `energy` and `turbulence` are those parts whole, and `self` is the bound component: `self.params`, `self.region`, and what you pass to another `@maths` function of the component. In a laminar flow `nut` is zero.

| Provider | Names |
|---|---|
| flow | `U`, `p` and one of `phif` (volume flux, m³/s) and `mdotf` (mass flux, kg/s), the other a formula of it; `VOF`, `DriftFlux`: also `p_rgh`, `alpha`, `alphaf`; `EFM`: `U`, `h`, `phif`, `film_flux` |
| material | `nu`, `rho`; `IdealGas`: `cp`, `gamma`, `Pr`, `R`; `ConductingSolid`: `rho`, `cp`, `rhocp`, `kappa`, `kappaf` (no `kappa` for an `Orthotropic` one); `TwoPhaseMixture` with conductivities: `kappa` |
| turbulence | `nut`; k-ω family: `k`, `omega`; SST and LKE: `y` (wall distance); LKE: `kl`; `KEquation`: `k` |
| energy | `T`; enthalpy or internal energy of a gas: `he`, `keff`; `TotalEnergy`: `rhoE`, `kappaf`; incompressible flow: `kappaf`; two-phase flow: `he`, `rhoh`, `kappaf` and, where a phase melts, `f_l`, `alpha_solid` |
| your models | the names of their `fields` |

`describe(sim)` lists the fields of a simulation. A gradient, an effective viscosity or a value at the faces has no name: write `grad(U)`, `nu + nut`, or read the field where a face value is meant.

A model that reads a field another model solves later in the same pass sees the value of the previous pass, and a warning says so when the case is bound. `lagged(::MyModel) = (:T,)` states that it is meant.

### `update!`, `derived!`, `start!`

- `update!(model)`: its equations, once in every pass of the algorithm, at the slot of the model. The default slot is `AfterFlow()`, the end of a time step or steady iteration; `slot(::MyModel) = AfterCorrection()` or `At(slot, model)` in a case moves it, and `Every(n, model)` updates it every `n` steps.
- `derived!(model)`, optional: the derived fields from the solved ones. It is called after each `update!` and at the start of a run, unless the case gave them.
- `start!(model)`, optional: what follows from the initial values, on the first run, such as a wall distance or an enthalpy from the given temperature.
- `max_dt(model)` limits the time step; `begin_step!`, `residuals`, `checkpoint_state` and `restore_state!` are for state and equations that the framework does not hold.

### A learned model

`X = feature_matrix(features)` gives the present values of a list of features, a row for each and a column for every owned cell, on the device of the mesh. The network, any callable on a matrix, gives a value for each cell, `nut_ml .= $(vec(network(X)))` (`docs/templates/learned_model_template.jl`).

`Sample(features; targets=(:nut,))` writes the training data from the same list, for example `(invariants(grad(:U)), :wall_distance)`, so training and inference read the same features.

### Models that act on other equations

A model gives sources to the equations of other components with `sources(model, physics)`, keyed as the `sources` of `Physics`, so the user lists the model alone. A source is a formula of names, of the fields the model computes among others: `sources(::LaserRayTracer, physics) = (T=@field(:q_laser),)` heats the surface of a melt with the field `q_laser` of the model (`examples/laser_ray_tracer.jl`). A network that gives a source for every cell in one batch is written the same way.

The `update!` of the ray tracer uses three operations for the surface of a two-phase flow, which run on every backend: [`interface_facets!`](@ref) lists its pieces in the cells of this rank, [`gather!`](@ref) gives every rank the whole list, and [`sum_by_cell!`](@ref) adds a list of values to their cells in an order that depends on neither threads nor ranks.

## Defining and solving equations

The terms of an equation of `φ`:

| Term | Is |
|:-----|:---|
| `Time(φ)`, `Time(ρ, φ)`, `Time(φ + φ^3)` | ``\partial\phi/\partial t``, ``\partial(\rho\phi)/\partial t``, ``\partial f(\phi)/\partial t`` |
| `Divergence(ϕ, φ)` | ``\nabla\cdot(\phi_f\varphi)`` by the face flux `ϕ` |
| `Divergence(ϕ, φ; with=K)` | ``\nabla\cdot(\phi_f(\varphi + K))`` of a known field `K`, the two limited together (`he` with the kinetic energy) |
| `Laplacian(Γ, φ)` | ``\nabla\cdot(\Gamma\nabla\varphi)`` |
| `Si(S, φ)` | ``S\varphi``, solved with `φ`; on the left `S ≥ 0` helps the solver |
| `ViscousStress(μ, U)` | ``\nabla\cdot[\mu(\nabla U + \nabla U^T - \frac{2}{3}(\nabla\cdot U)I)]`` |
| `ElasticStress(λ, μ, u)` | ``\nabla\cdot[\mu(\nabla u + \nabla u^T) + \lambda(\nabla\cdot u)I]`` |
| `FaceFlux(F, φ)` | ``\nabla\cdot F`` of a flux you give, treated as one of the equation |
| `Production(ρ, S)` | the source ``\rho S``, which the wall function of `φ` replaces beside a wall |

- What is no term is a source: `== rho*α*S²`, `== -grad(p)`, `== 0`. A coefficient or source is a number, a field or a formula, of the unknown too.
- `mdotf` carries a quantity per unit mass and goes with a density, `Time(rho, k) + Divergence(mdotf, k)`; `phif` carries one per unit volume, `Time(φ) + Divergence(phif, φ)`. A mix of the two is an error. Both fluxes are there in every flow.
- An equation can be given a name first and used several times: `U_eqn = Time(U) + ... == 0`, then `solve!(U_eqn)`, `flux(U_eqn)`. An equation of a `TensorField` or `SymmetricTensorField` is one of each component; its conditions take an `SMatrix{3,3}`.
- Write the equation of a vector as one equation, not one for each component. It is assembled once: one matrix with a right-hand side for each component, and one evaluation of the face fluxes, conditions and relaxation. With `Jacobi()` the components are solved together too, each with its own stopping test. Terms that couple them read the values from before the solve.
- The linear solver follows from the terms unless the case names one: `Cg()` for a symmetric matrix, `Bicgstab()` with a `Divergence`. `AMG()` serves both.
- `solve!(equation; options...)` takes `bounds`, `correctors` (non-orthogonal corrections of a pressure) and `relaxation`: `DiagonalDominance()` (the default), `MatrixRelaxation()`, `FieldRelaxation()` or `nothing`. With `FieldRelaxation()`, the default of a pressure, `relax!(equation)` blends the solution with the value before the solve. `?Equation` lists the rest.
- An equation is bound once and keeps the options of its first `solve!` or `advance!`. Other ones given later are an error; a later call may leave them out. `reference`, the value that fixes a pressure no boundary does, and `force`, a source that [`split_pressure`](@ref) leaves out, are no options and may change.
- For the same reason a coefficient that is a plain Julia number may not change from one call to the next, which is an error: a number that changes is `Δt`, `time`, a `ScalarSpec` of the model, or is stored in a field.
- `sim.region.equations` holds the bound equations of a run; showing one prints its schemes, conditions, solver settings and last residuals.

### Explicit integration

`advance!(equation; integrator)` takes the time step explicitly, by default with the integrator of the run or `FEuler()`. A `do` block says what is stored between the stages, before each one after the first (`U .= hU/h` in the shallow-water example below). Formulas need no such block: they follow the unknown. `FEuler()`, `RK2()` (Heun) and `SSPRK3()` are time accurate and strong-stability-preserving; `RK3()`, `RK4()` and `RK5()` are Jameson's multistage schemes for steady problems. The step must satisfy the Courant and diffusion limits of the scheme; `dt=` takes an array for a step per cell. A new integrator is a subtype of `AbstractIntegrator` with `stages(integrator)`.

### Bounded transport

`bounds=` says what keeps an unknown admissible, one or a tuple applied in order after each solve or stage: `NeighbourAverage()` (a negative value takes the mean of the positive values around it), a clamp `(lo, hi)` of numbers or formulas and, for an explicit transport, `FluxCorrected(bounds)`, which limits the fluxes and so conserves the quantity. This is the volume fraction of `VOFPISO`, `ϕ_c` the flux that keeps the interface sharp:

```julia
α_eqn = Time(alpha) + Divergence(phif, alpha) + FaceFlux(ϕ_c, alpha) == 0
advance!(α_eqn; integrator=FEuler(), bounds=FluxCorrected(LocalExtrema(0, 1)))
alpha_flux .= flux(α_eqn)
```

The step takes the upwind flux of the old values and the largest part of what the terms add to it that keeps every cell within the bounds: `(lo, hi)`, or `LocalExtrema(lo, hi)`, the extrema of the cell and its neighbours. `flux(α_eqn)` is the flux the step took.

### Coupled systems

`solve!` of several linear equations solves them together, each for its own unknown: the unknown of the first of its terms that no equation before it has. Their terms on one another are implicit; `Explicit(term)` evaluates one at the present values instead.

```julia
u_eqn = -Laplacian(ν, u) + Divergence(ϕ, p; scheme=Linear()) == fu
p_eqn = -Laplacian(ε, p) + Divergence(ϕ, u; scheme=Linear()) == fp
solve!(u_eqn, p_eqn; reference=(p=0.0,))
```

The default `solver=FieldSplit()` is a flexible Krylov method on all unknowns, scalars and vectors, preconditioned by a solve of each equation in turn with its own settings (`solvers.u`, an approximate one: `rtol=0.1`, `AMG()` for an elliptic equation). It acts through differences of the residuals, so every coupling counts, also one that no matrix holds, such as a pressure gradient given as a source. For scalars, a `SolverSetup` gives one matrix of blocks, with a block of coefficients for each pair of neighbouring cells.

### Nonlinear equations

`newton!(phi_eqn, mu_eqn; solver, rtol)` solves equations, nonlinear or not, together by Newton's method on their residuals, time derivatives included. Coefficients, sources and what they are made from follow the unknowns at each evaluation. `docs/templates/coupled_pde_template.jl` solves the two equations of a phase field so.

No derivative is written: the Krylov method takes the action of the Jacobian from differences of the residual, and the matrices of the equations precondition it. So the converged solution does not depend on what the matrices leave out, only the number of iterations does. `step=Backtracking()` shortens a step that does not reduce the residual, `FullStep()` takes it whole. It returns `(; converged, iterations, residual, linear_iterations)`.

Where the second unknown depends strongly on the first, as the pressure of a porous solid does on its strain, a term added to the matrix and taken off the residual, `Si(β, p) - Explicit(Si(β, p))`, stands for the part the first solve leaves out (the Schur complement). It changes the iterations, not the solution; `examples/2D_consolidation.jl` does this.

### Several fields as one unknown

A `StateField` holds the conserved fields of a system of conservation laws, and one equation advances them together. A flux of your own is a type that holds what it reads, with three functions of the law. For the shallow-water equations, ``W = (h, hU)``:

```julia
import Adapt
import XCALibre: state_flux, conditions, conserved, physical_flux, wave_speed
struct ShallowWater{H,V,T} <: StateFlux
    h::H
    U::V
    g::T
end
Adapt.@adapt_structure ShallowWater
conserved(::ShallowWater, (h, U)) = (h, h*U)
physical_flux(F::ShallowWater, (h, U), n) = (h*(U⋅n), h*(U⋅n)*U + F.g*h^2/2*n)
wave_speed(F::ShallowWater, (h, U), n) = abs(U⋅n) + sqrt(F.g*h)

@maths function update!((; h, U, hU)::Water)
    hU .= h*U
    W = StateField((; h, hU))
    advance!(Time(W) + Divergence(ShallowWater(h, U, 9.81), W; scheme=Upwind()) == 0; integrator=RK2()) do
        U .= hU/h
    end
    U .= hU/h
end
```

`conditions(::ShallowWater) = (:h, :U)` names the fields whose boundary conditions the flux reads. Two methods of [`state_flux`](@ref) give it on the faces, `state_flux(F, face, scheme)` between two cells, from the `face_states` of the scheme, and `state_flux(F, face, c, laws)` at a boundary face, from the `face_value` of each condition; both end in `riemann_flux(Rusanov(), F, left, right, face.normal, face.area)`. `test/gate/pde.jl` has this example complete, with a dam break. A flux whose scheme reads gradients (`MUSCL`) holds them, `grad(h)`. Sources go by quantity, `Source((; hU=...))`. With `solve!` in place of `advance!` the state is solved at the new time with the settings `solvers.W`, one linearised step per call, whose matrix is made of the `state_jacobian` of the fluxes (`?state_jacobian`): a simplified one changes how fast the calls converge, not the solution. `Godunov` solves the equations of a gas this way (`src/Solvers/Solvers_4_Godunov.jl`).

### Automatic differentiation

With `using ForwardDiff`, a case written as a function of its parameters is differentiated as it is, `Simulation(...; value_type=eltype(p))` giving the fields the number type of the parameters. A dual number never enters a linear solver: each solve is one of the values and one per derivative, `A ∂x = ∂b - ∂A x`, with the same matrix and preconditioner. The user's side is described in [Derivatives of a simulation: sensitivity, uncertainty and design](@ref), and `examples/2D_transport_sensitivity.jl` compares every way with differences.

[`adjoint_gradient`](@ref) gives the gradient of one steady equation at the cost of one transposed solve ([`linsolve_transpose!`](@ref)). With explicit terms (a non-orthogonal mesh, `LinearUpwind`, a limiter) the matrix is not the derivative of the equation: with `using Enzyme`, [`residual_transpose`](@ref) supplies the exact one. For a flow, with a [`CellSum`](@ref) or a [`PatchSum`](@ref) as its objective, it differentiates one pass ``w \leftarrow P(w, p)`` of the algorithm, with each linear solve replaced by one sweep, and solves ``(I - \partial P/\partial w)^T\lambda = \partial J/\partial w``, by an LU factorisation where it fits in the free memory, else by iterations. A new model needs nothing for it but what a run in dual numbers needs:

- A number is converted to the type of the values it joins (`oftype(x, c)`, `value_type(φ)`), never to the float type of the geometry; type bounds are `<:Real`.
- Boundary laws, scheme weights, sources and closures are pure functions of numbers. `sqrt(x)` at `x = 0` has no finite derivative: guard it.

Files, mixed-precision solves, `Coupled()`, `newton!`, a matrix of blocks and an implicit state are refused in such a run.

## Implementing new algorithms

An algorithm (`SIMPLE`, `PISO`, ...) is the numerical content of one iteration; the driver, `run!(sim)`, owns the loop, the clock, the run log, stops and output. An algorithm is a struct of options, a subtype of `AbstractAlgorithm`, with functions of `XCALibre.Driver` (`?AbstractAlgorithm` has the contract). `docs/templates/algorithm_template.jl` writes a small one; a pressure–velocity coupling is shown below.

Required are `iterate!(solver)`, the equations of one outer pass, and `built_on`. Optional:

- `fields(algorithm)`: fields it owns beside those of the flow (a flux, a velocity it relaxes from), and `default_schemes(algorithm)` ([Schemes are the user's](@ref)).
- `start!(solver)`: what the first iteration reads, `phif .= flux(U)`, on the first run of a simulation. The models' `start!` come first.
- `derived!(solver)`: what follows from the solved fields and the models at the end of a step.
- `supports(::Type{<:MyAlgorithm}, scheme)`: time schemes it accepts besides `SteadyState()` and `Euler()`, `supports(::Type{<:MyAlgorithm}, ::CrankNicolson) = true`, or refuses, `= false`. A case with another one is refused when it is bound.
- `accepts(::Type{<:MyAlgorithm}, part)`: whether it solves this flow or energy model. `writes`: the fields of other parts it writes. `max_outer_loops`: 1 for one that advances its own state on each pass.
- `slots(::Type{<:MyAlgorithm})`: where the models are updated. The driver updates them around `iterate!`: `BeforeFlow()` at the start of a pass, `AfterCorrection()` at its end, when the fluxes satisfy continuity (energy), `AfterFlow()` at the end of a step (turbulence). An algorithm that adds a slot inside its pass (`AfterPhase()` of `VOFPISO`) calls `update_models!(solver, slot)` there. `closes_pass(...) = true` ends every pass as a step ends.
- `residuals(solver)`: normalised residuals of an algorithm that calls no `solve!`. `restart_flux(solver)`: the face flux written with the results, from which they restart a run, or `nothing`. `output_fields(solver, fields)`: the fields written with the results.

The other `@maths` functions of an algorithm take further arguments after the first, equations and formulas included. A pressure–velocity coupling is written so (`src/Solvers/Solvers_1_SIMPLE.jl`, `Solvers_0_incompressible.jl`):

```julia
@maths function iterate!((; U, p, phif, nu, nut, self)::SIMPLEFamily)
    U_eqn = Time(U) + Divergence(phif, U) - ViscousStress(nu + nut, U) == 0
    b = weight(self)
    solve!(U_eqn; force=-grad(p; less=b))
    correct_pressure!(self, U_eqn, b, p; memory=NoFluxMemory(), consistent=consistent(self.params, p))
end

@maths function correct_pressure!((; U, phif, pref, ncorrectors)::Union{Segregated,TwoPhasePISO}, U_eqn, b, p; final=false, coupling...)
    H, r = split_pressure(U_eqn, phif; coupling...)
    p_eqn = -Laplacian(r, p) == -div(phif)
    phif .= flux(H) + flux(r*b)
    solve!(p_eqn; reference=pref, correctors=ncorrectors)
    phif .= phif + flux(p_eqn)
    relax!(p_eqn; final)
    U .= H - r*grad(p; less=b)
end
```

- [`split_pressure`](@ref) gives the velocity of the solved momentum equation in terms of the pressure, ``U = H - r\nabla p``. The pressure equation is that of ``\nabla\cdot U = 0``, and `flux(p_eqn)` completes the flux exactly as its matrix balances it.
- `b` is a force on the faces, here the weight of the fluid, or `false` without one. [`driving_force`](@ref) balances it with the pressure on every face, so a fluid at rest stays at rest, and `grad(p; less=b)` is ``\nabla p - b`` in the cells.
- [`solve_with_pressure!`](@ref)`(U_eqn, p, phif)` solves momentum and continuity together instead (`Coupled`).
- `integrate!(Time(rho) == -div(mdotf))` sets a quantity from its rate, and `Time(χ, p; from=p⁰)` is the rate of the change of `p` since `p⁰` (`CPISO`).
- `first_pass(self)` and `last_pass(self)` tell the outer pass; `final` leaves out the relaxation in the last one.

Under a time scheme above first order the driver extrapolates to the evaluation time what the terms read explicitly, the fields declared `predicted` among them, and a midpoint scheme ends a step by advancing each level to ``t^{n+1}``, then calls `advanced!` (by default `derived!`). An algorithm needs no code for it.

### Time-step control

Every transient algorithm chooses its time step through one shared `TimeStepControl` (`src/Driver/Driver_11_time_step.jl`), made and called by the driver, so fixed, adaptive (`Adaptive`) and local (`LocalTimeStepping`) steps and MPI reductions are implemented once. An algorithm only lists its constraints:

```julia
@maths courant_criteria((; alpha, phif, max_interface_courant)::VOFPISO) = (ConvectiveCo(),
    FluxCo(:interface, abs(phif); weight=near_interface.(alpha), target=max_interface_courant))
```

* A `CourantCriterion` implements `courant_rate!(rate, criterion, model)`, filling the cell rates λ (1/s) such that the cell Courant number is λ·dt. It is held to `max_courant` of the mode unless it specialises `target_courant(criterion, mode)`. Most need no type: `FluxCo(name, flux; weight, target)` has the rate ½ w Σ|F_f|/V.
* A `TimeStepLimit`, listed in `time_step_limits(solver)`, implements `max_time_step(limit, model)`, an upper bound on `dt` in every mode, a fixed `dt` included (the capillary limit of the film). A model limits the step with `max_dt`.

Under `Adaptive` the next step is `dt·clamp(min_k(Co_k^target/Co_k), min_shrink, max_grow)`; a `tolerance` adds the factor of the error estimate, and the driver takes a step above it again. An explicit algorithm is one whose time scheme is an integrator (`supports(::Type{<:MyAlgorithm}, ::AbstractIntegrator)`): its shrink is not clamped, so `dt` never exceeds the stability limit, and it may take `LocalTimeStepping` (one criterion, then `cell_time_step(dt_control, clock)` holds the steps of the cells). A mode of your own is a subtype of `XCALibre.TimeIntegration.AbstractTimeStepping` with `update_dt!(ctrl, mode, model, iteration)`, which sets the step with `set_time_step!(ctrl, dt)`. Under a fixed `dt` the Courant numbers are computed only when a `Courant()` monitor reads them; a transient run with output adds one by default.

## Implementing new monitors

A monitor computes something from a region during a run: a line of a time series, a field written with the results, or both. It is a parameter struct, a subtype of `AbstractMonitor`, with one or more functions of `XCALibre.Driver` marked `@maths`. `?AbstractMonitor` has the contract. The loss of total pressure between two patches:

```julia
import XCALibre.Driver: measure

struct TotalPressureLoss <: AbstractMonitor
    inlet::Symbol
    outlet::Symbol
end
@maths function measure((; p, U, inlet, outlet)::TotalPressureLoss)
    p₀ = p + (U ⋅ U)/2
    (; loss=surface_average(p₀, inlet; weight=MassFlux()) - surface_average(p₀, outlet; weight=MassFlux()))
end
```

- `measure(m)`: a `NamedTuple` of numbers and vectors, one line of its time series each time the schedule fires; `measure(sim, TotalPressureLoss(:inlet, :outlet))` gives it now. `measure_units(m)`: the `SI.Dimension` of its entries by name, which label the header (`Fpx [N]`); it is not called on every rank.
- `update!(m)`: what it stores in the fields it declares with `fields`, when the schedule fires. A `ScalarSpec` is a number kept from step to step, `peak .= max(peak, maximum(quantity(field)))` in `docs/templates/monitor_template.jl`.
- `quantity(field)`: the field or formula of names that a parameter of the monitor gives, `:p` or `@field(:p + :rho*(:U⋅:U)/2)`.
- `table(m)`: `label => column` pairs (a sample of the cells, as `Sample` writes), written to `postProcessing/<name>/<step>.csv`. `outputs(m)`: `name => field` pairs written with the results, by default the declared ones. `finish!(m)`: at the end of each run.

A running mean is a subtype of `AbstractAccumulator` whose `add_sample!` moves its fields by the weight of a sample. The window, the time weights and the checkpoint are the framework's (`?XCALibre.Driver.AbstractAccumulator` has an example).

When a monitor is taken and where its series goes is no concern of its own: `every`, `start`, `stop`, `name` and `format` are keywords every monitor constructor takes, and make a [`Recorded`](@ref) of it. A constructor with keywords of its own passes the rest on, `MyMonitor(field; level=0.5, schedule...) = Recorded(MyMonitor(field, level); schedule...)`. Every rank calls `measure` and `update!`; the reductions of the framework are over all of them, others take `allreduce(region, op, x)`, and `is_root(region)` or `broadcast(region, x; root=1)` serve host work done on one rank. Many monitors need no type: `SurfaceAverage`, `SurfaceIntegral`, `VolumeAverage`, `VolumeIntegral`, `FieldMinMax`, `FieldAverage` and `FieldRMS` take a formula of names.

## Implementing new sources

A source adds `S = Su + Sp·φ` (per unit volume) to the equation of the solved field it is given under, `Physics(sources = (φ = (src,),))`. Most sources need no type: a formula of names, `@field(...)`, or `LinearSource(Su, Sp; group)` with two of them (user guide, [Sources](@ref)). A source with parameters of its own, units or a name in `describe(sim)` is a subtype of `AbstractSource` with one function, [`source`](@ref), here for a struct with the parameters `hv` and `T_inf`:

```julia
@maths XCALibre.source((; hv, T_inf)::Cooling) = (hv*T_inf, -hv)
```

- It gives `(Su, Sp)`, or `Su` alone, as formulas. The names are those of a model ([What it reads](@ref)): the parameters, any field of the region, `centre`, `volume`, `time` and `Δt`. Operators work too, `grad(T)`.
- `Sp ≤ 0` (checked): a positive `Sp` belongs in `Su`. In the equation of a vector `Sp` is a number, a vector (one coefficient for each component) or a 3×3 matrix, whose diagonal is implicit and the rest explicit.
- A parameter named `group`, the name of a cell group, restricts the source to it. `units(::Type{<:Cooling}) = (T_inf=SI.temperature,)` gives the dimensions of the parameters.

A source that is a shorthand for others defines `Equations.bind_source(src, region, φ, N, owner)`, which binds them, and may add sources to other equations through `Simulate.implied_sources(src, models, name)`; one that moves the frame of its cells sets `Simulate.moves_frame(src) = true` and gives the flux of the frame with `Simulate.frame_flux!(flux, src, mesh)`, which `flux(U)` subtracts. `RotatingZone` does all three.

## [Boundary conditions](@id contributor-boundary-conditions)

A boundary condition is a subtype of `AbstractBoundary` with a field `patch` and, usually, `value`, and its law, [`boundary_law`](@ref). The law gives the response of the field at a face of the patch. A total pressure at an inlet:

```julia
using LinearAlgebra
import XCALibre: boundary_law
struct TotalPressure{P,V} <: AbstractBoundary
    patch::P    # the patch name; binding swaps it for the patch
    value::V    # p0, in the element type of the field once bound
end
@maths boundary_law((; U, value)::TotalPressure) = Value(value - (U⋅U)/2)
```

A law is plain Julia for numbers, not a formula of fields: each name of the signature stands for its value at the face.

| Name | Is |
|:-----|:---|
| a parameter of the condition | its value; a function `(x, t, i)` of position, time and face index is evaluated at the face |
| a field of the region | `U`: in the cell of the face; a field of the faces, `phif`, `Uf`, `rhof`: on the face |
| what the condition keeps (`fields(bc, patch)`) | the value of the face |
| `normal`, `centre`, `area`, `delta` | the normal out of the region, the centre and area of the face, its distance to the centre of the cell |
| `time` | the time at which the equation is evaluated |

`grad(U)` and other formulas are no names of a signature. Two references may be given as the value of a parameter: [`other_side`](@ref)`(:T)` is the value of `T` across an interface, [`on_patch`](@ref)`(:q)` the data `q` that a component owns on the patch. With `Heated(patch) = Heated(patch, on_patch(:q))` the law of a heated wall is `@maths boundary_law((; q)::Heated) = DiffusiveFlux(q)`.

The law returns one of these responses. The framework lowers it for every term and convection scheme, and takes face values, normal gradients and boundary mass fluxes from it.

| Response | At the face |
|:---------|:------------|
| `Value(v)`, `Gradient(g)` | ``\varphi_f = v``, ``\partial\varphi/\partial n = g`` |
| `Mixed(a, b, v)` | ``a\varphi_f + b\,\partial\varphi/\partial n = v`` |
| `DiffusiveFlux(q)` | the diffusion term carries `q` per unit area, whatever the diffusivity |
| `Tangential(uₙ=0)` | the vector of the cell with the normal component `uₙ`; a scalar keeps the value of the cell |
| `Directed(d)` | the direction `d` with the normal component of the cell: a flow that enters under a pressure |
| `LaggedValue()` | the value of the cell, taken explicitly |

A response relates the face to the cell along the normal, at the distance `delta`. On cells that are not orthogonal to the boundary the framework gives it the value at the foot of that normal, from the gradient in the cell, so a law needs no term for the shape of the cell. It needs to know the part of that value in the face value, [`share`](@ref)`(response, face)`: 0 for a `Value`, 1 for a `Gradient`, between them for a `Mixed`. A condition with its own method of `face_value` gives its `share(bc, response, face)` too; `test_bc` compares the two. A condition for a patch that the flow leaves through gives the face the value of the cell, wherever the cell lies beside it, and states `share(::MyOutlet, r, face) = zero(face.delta)`, as `Zerogradient` does. The type of a condition is all that decides: the framework never asks what the velocity does at the patch.

A law returns one type for all faces: where the kind depends on the face, both branches give a `Mixed`, as `InletOutlet` does. A function of your own that needs names of the face is marked `@maths` with `here` as its last argument, and the law names `self` and `here` to call it, `y_plus(self, here)` (`wall_functions.jl`).

**Work on the whole patch.** `fields(bc, patch)` gives arrays the condition keeps, made with `face_array(patch, dims...)`, and `@maths prepare!((; X, Ux, network)::MyInlet) = ...` fills them at the start of every pass. Its names stand for whole arrays over the faces of the patch, and its body is plain Julia, so a network gives the velocity of an inlet with one call; the law then reads `Ux`, the value of its face. `kernel_view(bc)` gives the condition without what a kernel cannot hold, the network. The page [Inflow condition using Machine Learning](examples/04_2d-inflow-using-Flux.md) writes one.

**The cells beside the patch.** Wall functions set values in the cells: `cell_source((; ...)::MyBC, ::Production)` a source, `cell_constraint((; ...)::MyBC)` the value that a cell is fixed to, `cell_value((; ...)::MyBC)` the value of a derived field. They are marked `@maths` and read the same names as a law, except `time`; the framework averages them over the faces of each cell.

The rest has defaults (`?check_bc`): `begin_step!`, `checkpoint_state` and `restore_state!` for state kept across steps; `specialise(bc, E)`, which converts `value` to the element type of the field, for a condition whose value has another name; `units`; and the traits `impermeable`, `iswall`, `carries_shear`, `connects`, `fixes_value`, `gives_value`, `leaves_value`, `outflow`, `out_of_plane` and `foam_patch_type` (the OpenFOAM patch type written for the field). A condition of a patch whose faces the mesh connects (`Periodic`) has `connects(bc) = true` and no law ([Periodic pairs](@ref)). Add methods to the functions of the framework, by `import` or with their module as above: a function of the same name in your own module is not called.

## Interface laws

The law of an `Interface` is a subtype of `AbstractInterfaceLaw`, with functions of `XCALibre.Simulate` (`?AbstractInterfaceLaw` has the contract). It names the fields it couples, what each side sends the other, the response of the field on each side and the flux into the region of a side. These are written as the law of a boundary condition, with the side as a further argument. `other` holds what the other side sends. A contact resistance `R` between two solids:

```julia
import XCALibre: boundary_law
import XCALibre.Simulate: coupled_fields, sends, sent, coupled_flux, implicit_exchange
struct Contact{V} <: AbstractInterfaceLaw
    R::V # m²K/W
end
coupled_fields(::Contact) = (:T,)
sends(::Contact) = (:r, :T) # the resistance from the cell to the face, and the temperature of the cell
@maths sent((; T, kappaf, delta)::Contact, side) = (; r=delta/kappaf, T)
@maths function boundary_law((; R, kappaf, other)::Contact, side)
    h = 1/(oftype(kappaf, R) + other.r)
    Mixed(h, kappaf, h*other.T)
end
# the conductance between the two cells
@maths cell_to_cell((; R, kappaf, delta, other)::Contact, here) = 1/(oftype(delta, R) + other.r + delta/kappaf)
@maths coupled_flux((; T, other, self, here)::Contact, side) = cell_to_cell(self, here)*(other.T - T)
@maths implicit_exchange((; delta, self, here)::Contact, side) = (slope=cell_to_cell(self, here), response=one(delta))
```

- The framework binds the condition on both patches, matches the faces, moves the values (also between ranks) and tests that the two fluxes cancel.
- `side` is a `Side{k,name}`, `k` the first or second side of the `Interface` and `name` the coupled field: a law of several fields or of unlike sides has a method for each, `boundary_law((; ...)::MyLaw, ::Side{1,:U})`.
- `implicit_exchange` is optional: the `slope` of the flux with the field of the other side, and the `response` of the field this side sends to the unknown of its equation (`1/cₚ` for an enthalpy). With it `Monolithic` solves the coupled equations of the regions together; without it the field is exchanged between their solves. A model whose equation is solved so gives `linearise!(model)`, the coefficients that follow the unknown, and `solved!(model)`, what the unknown gives once solved, which returns whether the equation holds with it.
- `flux_scale` gives a flux below which the imbalance does not count. The flux named by `flux_name` is a column of `InterfaceBalance`.
- A law that also works at the port of a component says with `sends(law, side)` what a `PortSide` gives, and with `maps(law) = (Averaged,)` that it works at ports only (`FlowPort` in `src/ModelPhysics/4_flow_port.jl`).

## Components

A model without a mesh that is coupled to patches of the regions is an `AbstractComponent` (`?AbstractComponent` has the contract). It is written as a model is and names its `ports` beside. A port in the signature gives what its patch has, and `set!` gives what it shall have. The battery of `docs/templates/component_template.jl`, of heat capacity `C`, is cooled through a plate:

```julia
ports(::CellPack) = (:plate,)
fields(c::CellPack) = (T=ScalarSpec(c.T0),)
@maths function update!((; T, C, P, h, plate, Δt)::CellPack)
    T .= old(T) + Δt/C*(P + plate.Q)
    set!(plate; T, h)
end
```

It runs on the host, once per coupling pass before the regions, with the same inputs on every rank. Its named values are written to `postProcessing/<name>/values.csv`, kept by checkpoints, and the change of each in a pass is its residual, tested by the coupling loop and `Converged()`; `tolerance(component, name)` sets the limit (`1e-6`). `begin_step!` starts a time step, `max_dt` limits it.

A component that needs the faces of a patch rather than averages names the patches among its ports, `ports(c) = (:gas => :liner, :disc => :rim)`. It gives data per face with a `PatchFieldSpec`, which the condition of the patch reads with `on_patch(:name)` ([Boundary conditions](@ref contributor-boundary-conditions)); `SurfaceRadiation` is an example.

## Implementing new material laws

A material property that varies is a law: a struct `<: AbstractLaw` that declares the fields it reads with `dependencies` and is called with numbers, `law(x...)`, in the precision of `x`. The material evaluates it in every cell; a property given as a number stays a constant.

```julia
struct AffineCp{T} <: AbstractLaw
    a::T
    b::T
end
XCALibre.ModelFramework.dependencies(::AffineCp) = (:T,)
(l::AffineCp)(T) = oftype(T, l.a) + oftype(T, l.b)*T        # in the precision of T
XCALibre.ModelPhysics.integral(l::AffineCp, t0, t1) =         # optional: ∫cₚ dT in closed form
    (l(t0) + l(t1))/2*(t1 - t0)
```

Any property of `ConductingSolid` (`rho`, `cp`, `kappa`) and the viscosity and `cp` of `IdealGas` take a law. A law of `cp` defines the energy `he = ∫cₚ dT` (`integral`, by default Gauss-Legendre quadrature in `ln T`) and its inverse (`inverse_integral`, Newton on the integral), which the energy model, the conditions of `T` and the compressibility read. `test_material(ConductingSolid(rho=8000.0, cp=AffineCp(400.0, 0.2), kappa=15.0))` checks a law in the material that holds it: its values in `Float64` and `Float32`, the properties the material makes of it, that `temperature` inverts `enthalpy` and that `specific_heat` is its derivative.

## Implementing new convection schemes

A convection scheme gives the face value of the transported field seen from the cell ``P`` of the matrix row, for the flux ``\dot{m}`` leaving ``P``: ``\phi_f = w_P \phi_P + w_N \phi_N + \delta_f``. A new scheme is a singleton type and a few methods (see `?ConvectionScheme`):

- `face_weights(::MyScheme, face, flux) -> (wP, wN)`, required, with ``w_P + w_N = 1``.
- `has_correction(::MyScheme) = true` and `face_correction(::MyScheme, face, flux, c)` for an explicit (deferred) part ``\delta_f``.
- `requires(::MyScheme) = (CellGradient(),)` when the correction reads `c.∇φ_owner` or `c.∇φ_neighbour`; the framework then gives the gradient of the transported field, with its limiter.

Assembly, explicit face values (`face_value`), the `Bounded` wrapper and boundary faces (upwind values unless a boundary condition has code for the scheme) need nothing more.

## Implementing new time schemes

The `Time` term of every scheme is assembled by one operator, which calls two functions of the scheme (`XCALibre.Discretise`) per cell:

- `ddt_diagonal(::MyScheme, ρ, vol, step)`: the diagonal coefficient, from `ρ` at the new level, the volume levels `vol` (`new_volume(vol)`, `old_volume(vol, k)`; one value on a fixed mesh) and `step::StepData` (`dt`, `dt_prev`, `history`, the valid old levels).
- `ddt_source(::MyScheme, ρφ_olds, rate_old, vol, step)`: the right-hand side, from the tuple of previous levels `(ρⁿφⁿ, ρⁿ⁻¹φⁿ⁻¹, ...)`, `previous_levels(::MyScheme)` long (default 1, `BDF2` 2): the driver keeps them (`old(region, φ, k)`) and sets every level on the first step of a run.

`Euler` is `ρV/Δt` and `ρⁿφⁿV/Δt`. A scheme without a rate also gives its weights, `ddt_weights(::MyScheme, step) = (a₀, (a₁, a₂, ...))` for ∂ρφ/∂t = (a₀ρφⁿ⁺¹ − Σₖ aₖρφₖ)/Δt, which the rates (`ddt!`) combine old levels with; `BDF2` takes backward-Euler weights while `step.history < 2`.

A transient algorithm accepts a scheme other than `Euler` through `supports` ([Implementing new algorithms](@ref)). A scheme that keeps the rate of the step before (`keeps_rate(scheme) = true`, `GeneralizedAlpha`) has the driver keep that rate with the old levels and fill the source of each `Time` term once per step with `ddt_source`; the assembly reads it. The midpoint schemes (`CrankNicolson`, `GeneralizedAlpha`) solve the step at tⁿ⁺ᵅᶠ, and the driver ends it by advancing every level to tⁿ⁺¹.

A scheme of several implicit stages is a subtype of `MultistageScheme` and gives coefficients only: `tableau(::MyScheme)` (a `Tableau`: the stage weights, the stage times, the weights of the error estimate and its order), `starting_tableau(::MyScheme)` for the first step of a run, when no rate is known, and `stage_diagonal(::MyScheme)`, the diagonal γ of both. The driver repeats the outer passes at the time of each stage: between stages it keeps the rate of every `Time` term and fills the source of the next one, and the explicitly read fields are predicted from the last stage. An algorithm that `supports` these schemes needs no code for them. At the end of the step, `step_error!` combines the rates with the weights of the estimate (one reduction, so every rank decides the same); a step above `Adaptive(tolerance=...)` starts again from the old levels, which it has not changed.

## Checking your work

Every kind of extension has a file to copy and a conformance test, which runs the kind on a small mesh in memory and checks its contract. The CI runs the templates.

| Kind | Start from `docs/templates/` | Test (`using XCALibre.Testing`) |
|:-----|:-----------------------------|:--------------------------------|
| model | `model_template.jl` (a scalar carried by a flow), `pde_template.jl` (an equation without a flow), `coupled_pde_template.jl`, `learned_model_template.jl`, `k_omega_both_ways.jl` | `test_model(MyModel())`; with a case where it reads a flow, `test_model(MyModel(), () -> cavity_case(transient=true, models=(MyModel(),)))` |
| algorithm | `algorithm_template.jl` | `test_algorithm(MyAlgorithm(), () -> conduction_case(transient=true); outer_loops=(1, 2))` |
| monitor | `monitor_template.jl` | `test_monitor(MyMonitor(:p), () -> cavity_case(transient=true, iterations=6))` |
| source | `source_template.jl` | `test_source(MySource(...); field=:T)` |
| boundary condition | `bc_template.jl` | `test_bc(MyBC(:left, 1.0))` |
| interface law | [Interface laws](@ref) | `test_interface(MyLaw(...))` |
| component | `component_template.jl` | `test_component(MyComponent(), my_case)` |
| material law | [Implementing new material laws](@ref) | `test_material(ConductingSolid(...))` |
| convection scheme | `scheme_template.jl` | `test_scheme(MyScheme())` |

- **State.** `test_model` runs a case, takes a snapshot after a few steps, binds the case again, restores the snapshot, and asks that the next steps repeat bit for bit. A model that fails keeps state outside its `fields` ([State carried between steps](@ref)).
- **Stale values: the check mode.** `test_model`, `test_monitor` and `test_algorithm` run with `XCALibre.Maths.CHECKING[] = true`. Every kept value is then made again where it is read and compared, and a difference is an error that names the fields written without a `wrote!`. It is slow: set it for a few steps of a case of your own, and back to `false` after.
- **Coding rules.** `check_conventions("src/MyModel.jl")`, for a file or a folder, returns the places that break each rule; `CONVENTION_RULES` says what to write instead. They cover kernels, loops and mesh connectivity in solver and model code, names that spell out a case and duplicated one-line formulas, among others. The CI counts the places in `src/`, and each count may only go down.
- **What there is.** `XCALibre.components()` lists the kinds of each extension point, those of your own modules among them, `describe(T)` the contract of a kind and what it defines, and `describe(sim)` the fields and settings of a bound case. The contract is declared beside the abstract type, `contract(::Type{<:AbstractMonitor}) = (required=(), optional=(update!, measure, ...))`; a new extension point adds its type to `EXTENSION_POINTS` (`src/components.jl`) and declares its own.
- **The package.** `] test XCALibre` runs every tier, `Pkg.test("XCALibre"; test_args=["unit"])` one of them. The files of `test/gate/` check one theme each, on the CPU, a GPU and two MPI ranks; `julia -t 8 --project=<env> test/gate/run.jl cpu maths.jl` runs one file on one backend. `test/README.md` says what belongs where. `julia --project=docs docs/makeLocal.jl` builds the documentation with its examples.

## State carried between steps

State that lives from one step to the next is a field or a `ScalarSpec` of the component: these are saved and restored without code. `similar` and `stored` hold nothing that a later step may rely on. What follows is for the rest.

`snapshot(sim)` copies, and `restore!(sim, s)` puts back, everything a run carries from one step to the next; the checkpoint writer reads the same list. It has two parts, and a component is restart-complete when what it reads before writing in a step is in one of them:

- fields, `XCALibre.Simulate.state_fields(region)`: the cell and face fields of `region.fields`, the old levels the driver keeps, and what a component marks with `XCALibre.Simulate.restart_data!(region, name, field)` where it allocates it (a face flux, gradients an iteration starts from, the running mean of a monitor). Mark only what cannot be rebuilt from the other fields.
- other state, `checkpoint_state(x)` and `restore_state!(x, data)` (from `XCALibre.ModelFramework`, both or neither): a `NamedTuple` of numbers, symbols, tuples and small arrays (a time-step control, the accumulated weight of an average). The driver asks the algorithm, its models, the equations of the region, the boundary conditions and the monitors. A file checkpoint stores it as TOML and reads it back in the types of a newly bound component. Wrap in `BinaryState(x)` what TOML should not hold (an AMG hierarchy, a matrix-sized array) and in `History(x)` state that only grows (a log), which a snapshot holds by length and `restore_history!(x, data)` cuts back.

The clock, schedules, run log and the lengths of the series files are the driver's. `restore!` does not run `start!` again: a restored run continues from its face flux and old levels, and its log and series files are cut back to their length at the snapshot. `test/gate/restart.jl` checks one case per algorithm, model and time scheme.

A checkpoint (`Checkpoint(every=...)`) writes the same two parts under `checkpoints/<step>/` (`checkpoints/processor<rank>/<step>/` per rank): each field as an OpenFOAM binary file whose name is that of the field, the rest in `uniform/xcalibre/` with a manifest of the mesh, fields and numerical settings. A run with `restart = LatestCheckpoint()` puts the fields in, runs `start!`, which computes from them what the checkpoint lacks, and puts the whole checkpoint back over it. Decomposed `Output(format=OpenFOAM())` output is a restart source too: its cell fields go in before `start!`, its face flux after; there is no other state, so the first step is backward Euler and the log says so.

## Module organisation

Each concern has one home, and a module uses only those above it in the table (`Preprocess` and the mesh readers stand beside them). Look here first for where an operation belongs: a missing one is added to its home, not written where it is needed.

| Module | Remit |
|:-------|:------|
| `XCALibre.Multithread` | How work runs: `foreach_cell`, `foreach_face`, `launch!`, reductions, host and device arrays, work vectors, for every backend. |
| `XCALibre.Mesh` | Geometry and connectivity: cells, faces, patches, periodic and other connections, cell and face groups, mesh checks, reordering and motion. |
| `XCALibre.Fields` | Values on cells and faces: scalar, vector and tensor fields, their broadcasts and algebra, `Formula` expressions, units, neural features. |
| `XCALibre.ModelFramework` | What a component is: the terms of an equation, the contracts of models, sources, laws and components with ports, checkpoints of their state. |
| `XCALibre.TimeIntegration` | How a solution moves in time: time schemes and their weights, the clock, schedules, `Steady` and `Transient`, and the levels a region carries from step to step. |
| `XCALibre.Discretise` | A term to matrix rows and face fluxes: convection and diffusion schemes, the law of each boundary condition, connections, sources. |
| `XCALibre.Solve` | Linear systems: Krylov solvers, multigrid and other preconditioners, mixed precision, block matrices, residuals. |
| `XCALibre.Simulate` | What the user describes and what it binds to: `Configuration`, regions and their registry of fields, interfaces, ports, wiring checks. |
| `XCALibre.Calculate` | Operations on faces and cells: gradients, interpolation, divergence, surface sums, face terms and jumps, reconstruction. |
| `XCALibre.Equations` | An equation as a bound object: its assembly, relaxation, solve, explicit advance and residual, bounds, systems and Newton's method, states, adjoints. |
| `XCALibre.Maths` | `@maths`: formulas, the operators on them, what keeps their values current, loops, the names of a signature. |
| `XCALibre.IOFormats` | File formats: VTK, OpenFOAM, checkpoints on disk. |
| `XCALibre.ModelPhysics` | The physics: flows, materials and their laws, turbulence, energy, phase change, wall functions. |
| `XCALibre.ReferenceFrames` | Rotating frames and zones. |
| `XCALibre.Driver` | The run: `Simulation`, `run!`, the outer and time loops, coupling of regions, time-step control, log, monitors, checkpoints, `describe`. |
| `XCALibre.Postprocess` | Quantities of a solution: forces, wall shear, averages, probes, and the monitors that report them. |
| `XCALibre.Solvers` | The algorithms: `SIMPLE`, `PISO`, `Coupled`, `CPISO`, `VOFPISO`, `DriftFluxPISO`, `Godunov`, film and heat conduction, as compositions of the above. |
| `XCALibre.Distribute` | Mesh partitions, halo exchange and PETSc solves over MPI. |
| `XCALibre.Preprocess` | Synthetic inflow and other preparation of a case. |
| `XCALibre.UNV2`, `UNV3`, `FoamMesh`, `BlockMesher2D` | Mesh readers and a block mesher. |
| `XCALibre.Testing` | The conformance tests of the contracts (`test_model`, `test_scheme`, ...) and small meshes and cases to run them on. |

## Mesh and fields

What the code relies on ([`Mesh3`](@ref), [`Face3D`](@ref), [`Cell`](@ref) and [`Boundary`](@ref) list the arrays):

* Node, face and cell IDs are the index of their properties in the mesh arrays, e.g. `mesh.face_area[10]` (or `mesh.faces.area[10]`) is the area of the face whose ID is 10, and `mesh.faces[10]` builds that whole `Face3D`. Each property is its own array (`cell_volume`, `face_area`, `node_coords`, ...), so a kernel reads only the arrays it needs. Arrays are 1-indexed as standard in Julia.
* The normal of a boundary face points out of the domain. That of an internal face points from its owner cell with the smaller ID to the one with the larger. Since the discretisation loop is cell based, `mesh.cell_nsign` (`Int8`, aligned with `mesh.cell_faces`) stores 1 where the normal points out of the cell and -1 where it must be reversed.
* Boundary faces come first in the face arrays, patch by patch, followed by all the internal faces.
* A boundary face has one cell: its entry `Face3D.ownerCells` repeats the index, e.g. [3, 3].
* `mesh.cell_faces` lists the faces of each cell, its internal faces first and then those on the boundary: `mesh.cell_faces_range[i]` is the range of the internal ones, which couple cells in a matrix, and `mesh.cell_sides[i]` that of all of them, which a sum over the surface of the cell takes.

A [`ScalarField`](@ref) holds one value for each cell, a `FaceScalarField` one for each face (normally a flux). Vector and tensor fields hold one scalar field for each component. A field is indexed like an array: `p[i]` is a number, `U[i]` the `SVector{3}` of cell `i`, and an element of a tensor field an `SMatrix{3,3}`. Outside `@maths` functions fields broadcast on any backend, as one kernel for the whole expression, `@. U = H - r*G`, and [`@field`](@ref) makes a formula that is evaluated where it is read, `@field(rho*(nu + nut))`. A formula of names, `@field(:p + :rho*(:U⋅:U)/2)`, is for what is written before the fields exist: a monitor, a source, `sim[@field(...)]`.

## Work on the framework

Models, algorithms and monitors write formulas or the loops `@cells` and `@faces`, and need none of this.

### Kernel launches

* `foreach_cell(f, field)` and `foreach_face(f, field)` call `f(i)` for every cell or face of `field`, as one kernel on its backend. Write `f` as a `do i` block; the fields it captures reach the kernel without their mesh.
* `launch!(kernel, n, args...)` runs a `KernelAbstractions` kernel over `1:n` on the backend its array and field arguments share; arguments on different backends are an error.
* `faces_around(mesh)[i]` gives the faces `f` of cell `i`, those on the boundary included, with the sign `s` that turns their normal out of it. An operator that sums over them is one loop (below). `surface_sum!(g, result, mesh)` is the same loop for a sum that needs the cell across: it adds `g(f, s, i, j)` (face, outward sign, cell, cell across).
* A kernel that fills a field calls `wrote!(φ)` after it; with `ghosts=false` if it filled the owned cells only, or `exchange!(region, φ)`, which takes a tuple of fields as one message.

The first two reject a captured variable that is reassigned after capture (a `Core.Box`) or a captured mesh, with an error that names it. The workgroup size comes from the run (`Simulation(...; workgroup)`). On a GPU both return before the kernel ends: work on one backend runs in launch order, and a copy to the host or a reduction waits for it. Code that hands device memory to MPI or a raw pointer (PETSc), uses it from another task (CUDA streams are per task), or reads a wall-clock timer, calls `wait_device(x)` first, or times with `device_time(x)`.

### A new operator

An operator that turns values on the faces into values in the cells is a loop and one line. The divergence is

```julia
function div!(divF, F, mesh)
    around, V = faces_around(mesh), mesh.cells.volume
    foreach_cell(divF) do i
        outflow = @inbounds zero(divF[i])
        @inbounds for (f, s) ∈ around[i]
            outflow += s*F[f]
        end
        @inbounds divF[i] = outflow*inv(V[i])
    end
    made!(divF; ghosts=false)
end
Maths.apply(self, ::typeof(div), F) = from_faces((divF, F, r) -> div!(divF, F, mesh(r)), self, :div, F)
```

The loop reads `F[f]`, one value for each face. The boundary conditions, the schemes and the periodic pairs have done their work in that value, so the loop does not treat a boundary face apart. `from_faces` takes a formula of cell and face fields at the faces, evaluates it once for each face, keeps the result and makes it again when something it was made from has changed. A test on a small mesh with its exact answer completes it (`test/gate/operators.jl`).

### Halo exchanges

On a distributed mesh each rank holds its owned cells and one layer of ghost cells, copies of the cells across its processor faces. Each field records whether its ghost cells hold their owners' values, and an operation that reads a field across faces exchanges them first where they do not. The driver exchanges every cell field of a region before the first iteration. So a model or algorithm needs no exchange of its own:

* `solve!`, `advance!` and the operators exchange what they compute, a vector in one message. A formula of fields whose ghost cells are current is current there too. `div` fills owned cells only and is exchanged when it is read across faces.
* Global values go through the reductions `global_sum`, `global_max`, `global_min` and `global_any` (one all-reduce each, the identity on a serial mesh), or `allreduce(region, op, x)`; `maximum(φ)` and the integrals of an `@maths` function use them.

### Periodic pairs

Periodic patches join their faces in pairs, held by the mesh: `mesh.connections` gives the owning and partner face of each pair and the motion of the one onto the other (`LinearTransform`: a translation, or a turn about an axis), set by `connect(mesh, [(:a, :b)])`, by `distribute(...; periodic_patches)` or when `Simulation` binds a case with `Periodic(:a, :b)`. A pair is an interior face whose two cells sit on either side of the seam, and every operator treats it so; algorithm and model code does not name periodic types (a coding rule). Across a turn the cell beyond is an `Across` index: `φ[j]` is the value there in the axes of this side, so a face function written for interior faces needs no change; a formula that reads an array of its own at such an index takes `local_index(j)`. A new operator of the framework that needs something else per pair uses `connection_loop!` (`src/Calculate/Calculate_7_connections.jl`) and adds its result to the test *periodic pairs are faces of the whole domain* (`test/gate/operators.jl`).

**Data that follow the mesh.** Data computed once from the mesh geometry and kept between steps is registered where it is computed, `on_geometry!(region, () -> recompute!(...))`. `update_geometry!(sim)` runs these functions after the points of the mesh move; what `@maths` functions keep, a wall distance included, is made again too.

## Field output

At each write of the `Output` of a run the driver takes the fields the models declare with `FieldSpec` (`output=true` by default for a field of cells or nodes; `work_field` is not written), passes them through `output_fields(solver, fields)` of the algorithm, keeps the names the `Output` selects and hands them to `write_results` of the format. The driver keeps the schedules; writers hold no clock. A writer sorts its fields by `Fields.location`, `AtCell()`, `AtNode()` or `AtPatch(patch)`. A run with output on starts by writing `case.json`, which is `describe(sim)` as data; a new model or condition needs nothing to appear there.
