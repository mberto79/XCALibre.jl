# Contributor Guide
*Guidelines and practical information for contributing to XCALibre.jl*

## Introduction
---  

This page gives what is needed to customise, improve or extend XCALibre.jl; the [API reference](reference.md) lists every documented function.

XCALibre.jl began as a 1D diffusion code written to explore the Julia language, and was meant to be shared, to help students understand the Finite Volume Method and the implementation details that underpin CFD. That purpose remains, although it is now a more complete CFD package used by researchers and students to test new ideas. We welcome code contributions and hope to make the process as simple as possible; a few guidelines help us grow the package in a sustainable manner.

## Some guidelines
---

To help use keep the codebase consistent and allow us to merge future Pull Requests (PRs) more easily, we kindly request that contributors adhere to some basic guidelines. We are trying to strike a balance between consistency and ease of contribution by aiming not to be overly demanding on contributors. A minimum set of guidelines is provided below (subject to review as the codebase evolves), in no particular order:

### Code style

* Follow the [style guide](https://docs.julialang.org/en/v1/manual/style-guide/) recommended in the official Julia documentation
* Use camel case format for custom types e.g. `MyType`
* We prefer easy-to-read function names e.g. use `calculate_flux` over `calf` or similar. All in lower case and words separated with an underscore
* For internal variables feel free to use Unicode symbols, or camel case identifiers. However, please refrain from doing this for any top-level or user-facing API variables.
* Although Julia allows some impressive one-liners, please avoid. These can be hard to reason sometimes, aim to strike a balance between succinctness and clarity. 

### Code that reads like the maths

* Every layer, the framework included, is written as the maths it implements: a function is one concept, named as the maths names it, and composes the generic operations of the layer below.
* Each concern has one home that offers its operations ([Module organisation](@ref)). Other code composes them; a missing operation is added to its home, with its contract test.
* A name that joins two concepts is written as their composition (`dev2(G')`, not a `dev2_transpose`); a formula lives in one place; a name that spells out a case (`_internal`, `_boundary_kernel!`) asks for one generic operation that dispatches on the kind.
* `check_conventions` (run by the CI) counts kernels, loops and mesh connectivity in solver and model code, case names, concern leaks and duplicated one-line formulas; each count has a budget that only goes down.

### Code contribution
* Please open a PR for any code contributions against our `main` branch if your are contributing top level functionality that builds on existing code e.g. a new turbulence model or a new boundary condition (these contributions will typically be included inside one of the existing sub modules)
* For contributions that may require code reorganisation please do get in touch to ensure this aligns with any planned changes (open an issue). PRs will likely be requested against the current `dev` branch
* Ideally, all contributions will also include basic documentation and tests.

### Changelog entries
* Do not edit `CHANGELOG.md`. Instead, add one file per PR, `changelog/unreleased/<branch-name>.md`, with one line per entry starting with its category, e.g. `* fixed: ...` or `* added: ...`
* Categories are `added`, `changed`, `fixed`, `breaking`, `deprecated` and `removed`; one file can hold entries of several categories
* The PR link `[#N](@ref)` is added automatically at release time. Small changes users would not notice need no entry. See `changelog/README.md` for details

### Help wanted
* If you have specific expertise in MPI or Multi-GPU implementation and wish to get involved please get in touch.

## A model written as its equations
---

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

Formulas are the house style. In `src/`, models, algorithms and monitors are formulas; a loop there needs a reason, given in a comment on the line above it, `# loop: ...`, which `check_conventions` asks for. A formula that gets long or has branches becomes a small function of numbers used with a dot, as `strain_limiter.(S2, k, omega, y, nu, beta_plus)` in `RANS_kOmegaSST.jl`.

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
| `grad(φ)` | ``\nabla\phi`` in the cells, `G[a, b] = ∂U_a/∂x_b` of a vector, with the gradient scheme and limiter of `φ`; `limited=false` without the limiter |
| `div(F)` | ``\nabla\cdot F`` of a flux or of vectors on the faces |
| `flux(u)` | the flux through each face, `u⋅S`, relative to the frame in a rotating zone |
| `flux(equation)` | the flux of the solution of an equation just solved, as its matrix balances it |
| `convected(φ, ϕ)` | `φ` at the faces as the flux `ϕ` carries it, by the convection scheme of `φ` |
| `upwind(φ, ϕ)` | `φ` of the cell the flux `ϕ` comes from |
| `mean(φ; scheme, boundary, conditions)` | `φ` at the faces from its two cells: `Linear()`, `Midpoint()`, `Harmonic()`, `Weighted(w)`, `Smallest()` |
| `normal_gradient(φ)` | ``\partial\phi/\partial n`` at the faces |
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

- A function you call for its effect ends in `!` and stands alone on its line, `trace!(beam, time)`. In the first reading it is skipped, unless it is itself marked `@maths`: then it is read too.
- A function you call for a value is run in the first reading as well, on fields that hold no result yet: keep it free of side effects.
- An `if` is read along the branch it takes then. Let it depend on parameters; equations first met later are not in the run log.

An equation is made once. A coefficient that is a plain Julia number may not change from one call to the next, which is an error: a number that changes is `Δt`, `time`, a `ScalarSpec` of the model, or is stored in a field.

### How values stay current

Each field counts how often it was written. A gradient, a divergence, the values at the boundary faces or a `stored` formula remember the counts of all they were made from, and are made again where they are read after one of these changed. `.=`, `solve!`, the loops and every operation of the framework count their writes, and a field given to a function that stands alone counts as written by it. So does any field of a component whose `update!` is not marked `@maths`.

One case is left to you: code that writes into the arrays of a field by other means says so with `wrote!`.

```julia
using XCALibre.Fields: wrote!
copyto!(T.values, table)
wrote!(T; ghosts=false) # the ghost cells do not hold the new values yet
```

`XCALibre.Maths.CHECKING[] = true` finds a missing `wrote!`: every kept value is then made again where it is read and compared, and a difference is an error that names the fields. It is slow, and `test_algorithm` runs with it.

### Schemes are the user's

A model or algorithm never chooses a scheme for good. `Divergence(mdotf, k)`, `Laplacian(Γ, k)`, `grad(k)`, `convected(k, mdotf)` and `normal_gradient(k)` take the scheme, limiter and correction that the case gives for `k` in its `Schemes`. Where a field needs another default than that of `Schemes()`, the model or algorithm that solves it declares one, and the case overrides it:

```julia
default_schemes(::VOFPISO) = (alpha=Schemes(divergence=Bounded(TVD(VanLeer()))),)
```

What the case gives for `alpha` is taken; what it leaves out, all of it or one of its schemes, is this default, which also comes before the `default` entry of the case. `mean` and `upwind` name a scheme because the maths does: a harmonic mean of two conductivities in series, an upwind thickness of a film.

## Implementing new models
---

`?AbstractModel` lists the contract. Start from a template, each a complete file that the CI runs: `docs/templates/model_template.jl` (a scalar carried by a flow), `pde_template.jl` (an equation solved alone, without flow or material), `coupled_pde_template.jl` (several equations solved together), `learned_model_template.jl` and `k_omega_both_ways.jl`.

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

A name in a signature is looked up in this order: the fields of the component; its parameters (one that is `nothing` is skipped); the fields of the region (table below); `Δt` and `time`; the geometry; the parameters of the flow, the material, the energy and the turbulence model (`gravity`, `Tref`, `sigma`, `Pr_t`). The geometry is `centre` and `volume` of the cells, `centre`, `normal`, `area` and `delta` (the distance between the two cells) of the faces, and `filter_width` for an LES model. `flow`, `material`, `energy` and `turbulence` are those parts whole, and `self` is the bound component: `self.params`, `self.region`, and what you pass to another `@maths` function of the component. In a laminar flow `nut` is zero.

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

`feature_matrix(names)` gives the present values of a list of features, a row for each and a column for every owned cell, on the device of the mesh; the network, any callable on a matrix, returns a value per cell. From `docs/templates/learned_model_template.jl`:

```julia
@maths function update!((; nut_ml, network, features)::LearnedViscosity)
    X = feature_matrix(features)
    nut_ml .= $(vec(network(X)))
end
```

`Sample(features; targets=(:nut,))` writes the training data from the same list, for example `(invariants(grad(:U)), :wall_distance)`, so training and inference read the same features.

### Models that act on other equations

A model gives sources to the equations of other components with `sources(model, physics)`, keyed as the `sources` of `Physics`, so the user lists the model alone. `ProportionalTo(:q, c)` is `c` times a field the model computes. `examples/laser_ray_tracer.jl` heats the surface of a melt this way:

```julia
fields(::LaserRayTracer) = (q_laser=FieldSpec(ScalarField; solved=false, predicted=false), escaped_power=ScalarSpec())
slot(::LaserRayTracer) = AfterPhase()
sources(::LaserRayTracer, physics) = (T=ProportionalTo(:q_laser),)

@maths function update!((; q_laser, escaped_power, alpha, volume, time, self)::LaserRayTracer)
    beam = once(traced, self.params, self.region)
    interface_facets!(self.region, beam.facets, alpha, grad(alpha))
    gather!(self.region, beam.facets)
    trace!(beam, self.params, time)
    sum_by_cell!(q_laser, beam.cell, beam.absorbed)
    q_laser ./= volume
    escaped_power .= $(sum(beam.escaped))
end
```

Three operations for the surface of a two-phase flow run on every backend: [`interface_facets!`](@ref) lists its pieces in the cells of this rank, [`gather!`](@ref) gives every rank the whole list, and [`sum_by_cell!`](@ref) adds a list of values to their cells in an order that depends on neither threads nor ranks.

### Testing

The conformance tests are in `XCALibre.Testing`: `test_model(DiffusionDecay(1.0, 1.0))` for a model that stands alone, and with a case for one that reads the flow, `test_model(PassiveScalar(), () -> cavity_case(transient=true, iterations=4, models=(PassiveScalar(),)))`. `test_model` runs the case and checks the declarations, that the residuals are finite, and that the state is complete: after a few steps a snapshot is taken, the case is bound again (`rebind!`), the snapshot is restored, and the next steps must repeat bit for bit. The test is the same for formulas and loops. `check_conventions("src/MyModel.jl")` checks the coding rules.

## Defining and solving equations
---

The terms of an equation of `φ`:

| Term | Is |
|:-----|:---|
| `Time(φ)`, `Time(ρ, φ)`, `Time(φ + φ^3)` | ``\partial\phi/\partial t``, ``\partial(\rho\phi)/\partial t``, ``\partial f(\phi)/\partial t`` |
| `Divergence(ϕ, φ)` | ``\nabla\cdot(\phi_f\varphi)`` by the face flux `ϕ` |
| `Laplacian(Γ, φ)` | ``\nabla\cdot(\Gamma\nabla\varphi)`` |
| `Si(S, φ)` | ``S\varphi``, solved with `φ`; on the left `S ≥ 0` helps the solver |
| `ViscousStress(μ, U)` | ``\nabla\cdot[\mu(\nabla U + \nabla U^T - \frac{2}{3}(\nabla\cdot U)I)]`` |
| `ElasticStress(λ, μ, u)` | ``\nabla\cdot[\mu(\nabla u + \nabla u^T) + \lambda(\nabla\cdot u)I]`` |
| `FaceFlux(F, φ)` | ``\nabla\cdot F`` of a flux you give, treated as one of the equation |
| `Production(ρ, S)` | the source ``\rho S``, which the wall function of `φ` replaces beside a wall |

- What is no term is a source: `== rho*α*S²`, `== -grad(p)`, `== 0`. A coefficient or source is a number, a field or a formula, of the unknown too.
- `mdotf` carries a quantity per unit mass and goes with a density, `Time(rho, k) + Divergence(mdotf, k)`; `phif` carries one per unit volume, `Time(φ) + Divergence(phif, φ)`. A mix of the two is an error. Both fluxes are there in every flow.
- An equation can be given a name first and used several times: `U_eqn = Time(U) + ... == 0`, then `solve!(U_eqn)`, `flux(U_eqn)`.
- An equation of a `TensorField` or `SymmetricTensorField` is one of each component; its conditions take an `SMatrix{3,3}`.
- `solve!(equation; options...)` takes `bounds`, `correctors` (non-orthogonal corrections of a pressure), `reference` (the value that fixes a pressure no boundary does) and `relaxation`: `DiagonalDominance()` (the default), `MatrixRelaxation()`, `FieldRelaxation()` or `nothing`. With `FieldRelaxation()`, the default of a pressure, `relax!(equation)` blends the solution with the value before the solve. `?Equation` lists the rest.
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

`newton!` solves equations, nonlinear or not, together by Newton's method on their residuals, time derivatives included. Coefficients, sources and what they are made from follow the unknowns at each evaluation. The phase field of `docs/templates/coupled_pde_template.jl`:

```julia
@maths function update!((; phi, mu, M, kappa)::PhaseField)
    phi_eqn = Time(phi) - Laplacian(M, mu) == 0
    mu_eqn = Si(1, mu) + Laplacian(kappa, phi) == phi^3 - phi
    newton!(phi_eqn, mu_eqn; solver=SolverSetup(solver=Gmres(), rtol=1e-4), rtol=1e-8)
end
```

No derivative is written: the Krylov method takes the action of the Jacobian from differences of the residual, and the matrices of the equations precondition it. So the converged solution does not depend on what the matrices leave out, only the number of iterations does. `step=Backtracking()` shortens a step that does not reduce the residual, `FullStep()` takes it whole. It returns `(; converged, iterations, residual, linear_iterations)`.

Where the second unknown depends strongly on the first, as the pressure of a porous solid does on its strain, a term added to the matrix and taken off the residual, `Si(β, p) - Explicit(Si(β, p))`, stands for the part the first solve leaves out (the Schur complement). It changes the iterations, not the solution; `examples/2D_consolidation.jl` does this.

### Several fields as one unknown

A `StateField` holds the conserved fields of a system of conservation laws, and one equation advances them together. A flux of your own is a type that holds what it reads. Two methods give it between two cells and at a boundary face, and `riemann_flux` with `Rusanov()` needs only three functions of the law. The shallow-water equations, ``W = (h, hU)``:

```julia
using LinearAlgebra
import Adapt
import XCALibre: state_flux, conditions, conserved, physical_flux, wave_speed
import XCALibre.ModelFramework: fields, update!

struct ShallowWater{H,V,T} <: StateFlux
    h::H
    U::V
    g::T
end
Adapt.@adapt_structure ShallowWater
conserved(::ShallowWater, (h, U)) = (h, h*U)
physical_flux(F::ShallowWater, (h, U), n) = (h*(U⋅n), h*(U⋅n)*U + F.g*h^2/2*n)
wave_speed(F::ShallowWater, (h, U), n) = abs(U⋅n) + sqrt(F.g*h)

conditions(::ShallowWater) = (:h, :U)                      # the fields whose conditions it reads
function state_flux(F::ShallowWater, face, scheme)         # between the cells face.P and face.N
    hs, Us = face_states(scheme, F.h, nothing, face), face_states(scheme, F.U, nothing, face)
    riemann_flux(Rusanov(), F, (hs[1], Us[1]), (hs[2], Us[2]), face.normal, face.area)
end
function state_flux(F::ShallowWater, face, c, laws)        # at a boundary face, from its conditions and their laws
    P = face.cell
    hb, Ub = face_value(c.h, laws.h, F.h, face), face_value(c.U, laws.U, F.U, face)
    riemann_flux(Rusanov(), F, (F.h[P], F.U[P]), (hb, 2Ub - F.U[P]), face.normal, face.area)
end

struct Water <: AbstractModel end
fields(::Water) = (h=FieldSpec(ScalarField), U=FieldSpec(VectorField), hU=FieldSpec(VectorField))
@maths function update!((; h, U, hU)::Water)
    hU .= h*U
    W = StateField((; h, hU))
    advance!(Time(W) + Divergence(ShallowWater(h, U, 9.81), W; scheme=Upwind()) == 0; integrator=RK2()) do
        U .= hU/h
    end
    U .= hU/h
end
```

`nothing` stands for the gradient a scheme such as `Upwind()` does not read; hold `grad(h)` in the flux for `MUSCL`. Sources go by quantity, `Source((; hU=...))`. With `solve!` in place of `advance!` the state is solved at the new time with the settings `solvers.W`, one linearised step per call, whose matrix is made of the `state_jacobian` of the fluxes (`?state_jacobian`): a simplified one changes how fast the calls converge, not the solution. `Godunov` solves the equations of a gas this way (`src/Solvers/Solvers_4_Godunov.jl`).

### Derivatives of a run

With `using ForwardDiff`, a case written as a function of its parameters is differentiated as it is, `Simulation(...; value_type=eltype(p))` giving the fields the number type of the parameters. A dual number never enters a linear solver: each solve is one of the values and one per derivative, `A ∂x = ∂b - ∂A x`, with the same matrix and preconditioner. The user's side is described in [Derivatives of a simulation: sensitivity, uncertainty and design](@ref), and `examples/2D_transport_sensitivity.jl` compares every way with differences.

[`adjoint_gradient`](@ref) gives the gradient of one steady equation at the cost of one transposed solve ([`linsolve_transpose!`](@ref)). With explicit terms (a non-orthogonal mesh, `LinearUpwind`, a limiter) the matrix is not the derivative of the equation: with `using Enzyme`, [`residual_transpose`](@ref) supplies the exact one. For a flow, with a [`CellSum`](@ref) or a [`PatchSum`](@ref) as its objective, it differentiates one pass ``w \leftarrow P(w, p)`` of the algorithm, with each linear solve replaced by one sweep, and solves ``(I - \partial P/\partial w)^T\lambda = \partial J/\partial w``. A new model needs nothing for it but what a run in dual numbers needs:

- A number is converted to the type of the values it joins (`oftype(x, c)`, `value_type(φ)`), never to the float type of the geometry; type bounds are `<:Real`.
- Boundary laws, scheme weights, sources and closures are pure functions of numbers. `sqrt(x)` at `x = 0` has no finite derivative: guard it.

Files, mixed-precision solves, `Coupled()`, a matrix of blocks and an implicit state are refused in such a run.

## Implementing new algorithms
---

An algorithm (`SIMPLE`, `PISO`, ...) is the numerical content of one iteration; the driver, `run!(sim)`, owns the loop, the clock, the run log, stops and output. An algorithm is a struct of options, a subtype of `AbstractAlgorithm`, with functions of `XCALibre.Driver` (`?AbstractAlgorithm` has the contract). `docs/templates/algorithm_template.jl` writes a small one, a pressure–velocity coupling is shown below.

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
    solve!(U_eqn; force=-grad(p; beside=b))
    correct_pressure!(self, U_eqn, b, p; memory=NoFluxMemory(), consistent=consistent(self.params, p))
end

@maths function correct_pressure!((; U, phif, pref, ncorrectors)::Union{Segregated,TwoPhasePISO}, U_eqn, b, p; final=false, coupling...)
    H, r = split_pressure(U_eqn, phif; coupling...)
    p_eqn = -Laplacian(r, p) == -div(phif)
    phif .= flux(H) + flux(r*b)
    solve!(p_eqn; reference=pref, correctors=ncorrectors)
    phif .= phif + flux(p_eqn)
    relax!(p_eqn; final)
    U .= H - r*grad(p; beside=b)
end
```

- [`split_pressure`](@ref) gives the velocity of the solved momentum equation in terms of the pressure, ``U = H - r\nabla p``. The pressure equation is that of ``\nabla\cdot U = 0``, and `flux(p_eqn)` completes the flux exactly as its matrix balances it.
- `b` is a force on the faces, here the weight of the fluid, or `false` without one. [`driving_force`](@ref) balances it with the pressure on every face, so a fluid at rest stays at rest, and `grad(p; beside=b)` is ``\nabla p - b`` in the cells.
- [`solve_with_pressure!`](@ref)`(U_eqn, p, phif)` solves momentum and continuity together instead (`Coupled`).
- `integrate!(Time(rho) == -div(mdotf))` sets a quantity from its rate, and `Time(χ, p; from=p⁰)` is the rate of the change of `p` since `p⁰` (`CPISO`).
- `first_pass(self)` and `last_pass(self)` tell the outer pass; `final` leaves out the relaxation in the last one.

Under a time scheme above first order the driver extrapolates to the evaluation time what the terms read explicitly, the fields declared `predicted` among them, and a midpoint scheme ends a step by advancing each level to ``t^{n+1}``, then calls `advanced!` (by default `derived!`). An algorithm needs no code for it. Check one with `test_algorithm(SweptConduction(), () -> conduction_case(transient=true); outer_loops=(1, 2))`, which also makes every value again where it is read, to find a stale one, and compares `run!` with single steps.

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
---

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

When a monitor is taken and where its series goes is no concern of its own: `every`, `start`, `stop`, `name` and `format` are keywords every monitor constructor takes, and make a [`Recorded`](@ref) of it. A constructor with keywords of its own passes the rest on, `MyMonitor(field; level=0.5, schedule...) = Recorded(MyMonitor(field, level); schedule...)`. Every rank calls `measure` and `update!`; the reductions of the framework are over all of them, others take `allreduce(region, op, x)`, and `is_root(region)` or `broadcast(region, x; root=1)` serve host work done on one rank. Many monitors need no type: `SurfaceAverage`, `SurfaceIntegral`, `VolumeAverage`, `VolumeIntegral`, `FieldMinMax`, `FieldAverage` and `FieldRMS` take a formula of names. Check one with `test_monitor(TotalPressureLoss(:left, :right), () -> cavity_case(transient=true, iterations=6))`.

## Implementing new sources
---

A source adds `S = Su + Sp·φ` (per unit volume) to the equation of the solved field it is given under (`Physics(sources = (φ = (src,),))`; `?AbstractSource` has the contract). Most sources need no type: a formula of names, `@field(...)`, or `LinearSource(Su, Sp; group)` with two of them (user guide, *Sources*). A source that needs one is a struct, a subtype of `AbstractSource`, with a function of the values in one cell:

- `source(src, cell, data, step)`: required. `(Su, Sp)` in cell `cell`, run inside the assembly, so it is type-stable and allocates nothing; `step.time` and `step.dt` are the time. `Sp ≤ 0` (checked): a positive `Sp` belongs in `Su`, lagged. On a vector field `Sp` is a number, a vector (one coefficient per component) or a 3×3 matrix, whose diagonal is implicit and the rest explicit (the Coriolis force of a rotating zone).
- `dependencies(::Type{<:MySource})`, optional: what it reads by local name, `(rho=:rho, gT=grad(:T))`, read as `data.rho[cell]`, `data.gT[cell]`. `data.centre` holds the cell centres.
- `units(::Type{<:MySource})`, optional: the dimensions of its parameters.

A field `group` whose type is a parameter restricts the source to a cell group: the user gives the group's name, and the source contributes nothing outside the group. An `AbstractFieldSource` instead fills a whole cell field with `update!(src, S, data, clock)` before each assembly, for work done in batches. A source that is a shorthand for others binds as them through `Equations.bind_source(src, region, φ, N, owner)` and may add sources to other equations through `Simulate.implied_sources(src, models, name)`; one that moves the frame of its cells sets `Simulate.moves_frame(src) = true` and gives the flux of the frame with `Simulate.frame_flux!(flux, src, mesh)`, which `flux(U)` subtracts. `RotatingZone` does all three. `docs/templates/source_template.jl` writes a small source, and `test_source(MySource(...); field=:T)` checks one.

## Boundary conditions
---

A boundary condition is a type with a field `patch` (the patch name; binding swaps it for the patch) and, usually, `value`, and one required method, its law: `boundary_law(bc, face, data, step)` returns one response per boundary face, `Value(v)`, `Gradient(g)`, `Mixed(w, g, v)`, `DiffusiveFlux(q)`, `Tangential()` or `LaggedValue()`. The framework lowers the response for every term and convection scheme, and takes face values, normal gradients and boundary mass fluxes from it. `face` gives `index`, `cell`, `patch_index`, `area`, `normal`, `centre` and `delta`, and `step.time` the time. A total pressure at an inlet:

```julia
import XCALibre: boundary_law, dependencies

struct TotalPressure{P,V} <: AbstractBoundary
    patch::P    # the patch name; bind swaps it for the patch
    value::V    # p0, in the element type of the field once bound
end
dependencies(::Type{<:TotalPressure}) = (U=:U,)
@inline function boundary_law(bc::TotalPressure, face, data, step)
    U = data.U[face.cell]
    Value(bc.value - (U⋅U)/2)
end
```

The optional functions have defaults (`?check_bc`):

- `dependencies(::Type{<:MyBC}) = (U=:U,)`: the fields the law reads, passed in `data`.
- `fields(bc, patch)`: values the condition keeps on its patch, `(height=face_array(patch, 1), Ux=face_array(patch))`. They are made once, are part of `data`, and `prepare!(bc, patch, data, clock)` fills them at the start of every outer pass, for work on the whole patch such as a network. `patch` has `faces`, `centres`, `normals` and `areas`. `begin_step!`, `checkpoint_state` and `restore_state!` keep state across steps and restarts.
- `cell_source`, `cell_constraint` and `cell_value` act on the cells next to the patch (wall functions: the `Production` source, the row of a cell, an eddy viscosity); the framework averages them over the faces of each cell.
- Traits: `impermeable`, `iswall`, `carries_shear`, `connects`, `fixes_value`, `leaves_value`, `upwind_biased`, `foam_patch_type` (the OpenFOAM patch type written for the field).
- `specialise(bc, E)` converts the value to the element type of the field; `kernel_view(bc)` gives the device form of what the law reads.

Define these as methods of the framework's functions, with the `import` above (`import XCALibre.Discretise: fields, prepare!, kernel_view` for the others); a function of the same name in your module is not called. `test_bc(MyBC(:inlet, 1.0))` of `XCALibre.Testing` checks the contract, that the law is inferred and allocates nothing, every lowering, the constant solution and `Float32`.

A condition of a patch whose faces the mesh connects (`Periodic`) defines `connects(bc) = true` and no law ([Periodic pairs](@ref)). A condition on a patch of an `Interface` reads a field of the other region with `dependencies(::Type{<:MyBC}) = (T_other=other_side(:T),)`, one value per face: `data.T_other[face.patch_index]`.

## Interface laws
---

The law of an `Interface` is a subtype of `AbstractInterfaceLaw` (`?AbstractInterfaceLaw` has the contract; its functions are those of `XCALibre.Simulate`). It names the fields it couples, says what each side sends the other per face, gives the response of the field on each side as a boundary condition does, and gives the flux through a face into its region. The framework binds the condition on both patches, matches the faces, moves the values (also between ranks) and tests that the two fluxes cancel. A contact resistance `R` between two solids, for example:

```julia
using XCALibre.Testing
import XCALibre.Simulate: coupled_fields, sends, sent, boundary_laws, coupled_flux, implicit_exchange, dependencies

struct Contact{V} <: AbstractInterfaceLaw
    R::V # m²K/W
end
coupled_fields(::Contact) = (:T,)
dependencies(::Contact, side) = (T=:T, k=:kappaf)
sends(::Contact) = (:r, :T) # the resistance from the cell to the face, and the temperature of the cell
sent(::Contact, side, face, data) = (r=face.delta/data.k[face.index], T=data.T[face.cell])
function boundary_laws(law::Contact, side, face, data)
    h = 1/(oftype(face.delta, law.R) + data.other.r[face.patch_index])
    Mixed(h, data.k[face.index], h*data.other.T[face.patch_index])
end
conductance(law::Contact, face, data) =
    1/(oftype(face.delta, law.R) + data.other.r[face.patch_index] + face.delta/data.k[face.index])
coupled_flux(law::Contact, side, face, data) =
    conductance(law, face, data)*(data.other.T[face.patch_index] - data.T[face.cell])
implicit_exchange(law::Contact, side, face, data) = (slope=conductance(law, face, data), response=one(face.delta))

test_interface(Contact(0.1)) # on two conducting slabs
```

`implicit_exchange` is optional: the slope of the flux with the field of the other side, and that of this field with the unknown of its equation (`1/cₚ` for an enthalpy). With it `Monolithic` solves the coupled equations of the regions together; without it the field is exchanged between their solves. A model whose equation is solved so gives `linearise!(model)`, the coefficients that follow the unknown, and `solved!(model)`, what the unknown gives once solved, which returns whether the equation holds with it (`?AbstractModel`); its `update!` calls the same two.

The flux a law gives a name with `flux_name` is a column of `InterfaceBalance`. A law that also works at the port of a component says with `sends(law, side)` what a `PortSide` gives, and with `maps(law) = (Averaged,)` that it works at ports only (`FlowPort` in `src/ModelPhysics/4_flow_port.jl`).

## Components
---

A model without a mesh that is coupled to patches of the regions is an `AbstractComponent` (`?AbstractComponent` has the contract). It is written as a model is and names its `ports` beside. A port in the signature gives what its patch has, and `set!` gives what it shall have. This is the battery of `docs/templates/component_template.jl`, of heat capacity `C`, cooled through a plate:

```julia
ports(::CellPack) = (:plate,)
fields(c::CellPack) = (T=ScalarSpec(c.T0),)

@maths function update!((; T, C, P, h, plate, Δt)::CellPack)
    T .= old(T) + Δt/C*(P + plate.Q)
    set!(plate; T, h)
end
```

It runs on the host, once per coupling pass before the regions, with the same inputs on every rank. Its named values are written to `postProcessing/<name>/values.csv`, kept by checkpoints, and the change of each in a pass is its residual, tested by the coupling loop and `Converged()`; `tolerance(component, name)` sets the limit (`1e-6`). `begin_step!` starts a time step, `max_dt` limits it.

A component that needs the faces of a patch rather than averages names the patches among its ports, `ports(c) = (:gas => :liner, :disc => :rim)`. It gives data per face with a `PatchFieldSpec`, which a boundary condition reads with `on_patch(:name)` among its dependencies; `SurfaceRadiation` is an example. `XCALibre.Testing.test_component` runs a component in a case and checks its contract, that it repeats after `restore!` and that a restart continues it.

## Implementing new material laws
---

A material property that varies is a law: a struct `<: AbstractLaw` that declares the fields it reads and is called with numbers, `law(x...)`, in the precision of `x`. The material evaluates it in every cell; a property given as a number stays a constant.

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

Any property of `ConductingSolid` (`rho`, `cp`, `kappa`) and the viscosity and `cp` of `IdealGas` take a law. A law of `cp` defines the energy `he = ∫cₚ dT` (`integral`, by default Gauss-Legendre quadrature in `ln T`) and its inverse (`inverse_integral`, Newton on the integral), which the energy model, the conditions of `T` and the compressibility read. `test_material(ConductingSolid(rho=8000.0, cp=AffineCp(400.0, 0.2), kappa=15.0))` checks a material with laws: it evaluates the laws in `Float64` and `Float32`, runs `update!` of the material on a small mesh, and checks that `temperature` inverts `enthalpy` and that `specific_heat` is its derivative.

## Implementing new convection schemes
---

A convection scheme gives the face value of the transported field seen from the cell ``P`` of the matrix row, for the flux ``\dot{m}`` leaving ``P``: ``\phi_f = w_P \phi_P + w_N \phi_N + \delta_f``. A new scheme is a singleton type and a few methods (see `?ConvectionScheme`):

- `face_weights(::MyScheme, face, flux) -> (wP, wN)`, required, with ``w_P + w_N = 1``.
- `has_correction(::MyScheme) = true` and `face_correction(::MyScheme, face, flux, c)` for an explicit (deferred) part ``\delta_f``.
- `requires(::MyScheme) = (CellGradient(),)` when the correction reads `c.∇φ_owner` or `c.∇φ_neighbour`; the framework then gives the gradient of the transported field, with its limiter.

Assembly, explicit face values (`face_value`), the `Bounded` wrapper and boundary faces (upwind values unless a boundary condition has code for the scheme) need nothing more. `docs/templates/scheme_template.jl` writes QUICK this way. `test_scheme(MyScheme())` checks the contract, consistency, assembly, order, `Float32` and that nothing is allocated.

`XCALibre.Testing` also builds meshes in memory (`test_mesh_2d`, `test_mesh_3d`) and runs the coding rules of the CI on a file or folder (`check_conventions`).

## Implementing new time schemes
---

The `Time` term of every scheme is assembled by one operator, which calls two functions of the scheme (`XCALibre.Discretise`) per cell:

- `ddt_diagonal(::MyScheme, ρ, vol, step)`: the diagonal coefficient, from `ρ` at the new level, the volume levels `vol` (`new_volume(vol)`, `old_volume(vol, k)`; one value on a fixed mesh) and `step::StepData` (`dt`, `dt_prev`, `history`, the valid old levels).
- `ddt_source(::MyScheme, ρφ_olds, rate_old, vol, step)`: the right-hand side, from the tuple of previous levels `(ρⁿφⁿ, ρⁿ⁻¹φⁿ⁻¹, ...)`, `previous_levels(::MyScheme)` long (default 1, `BDF2` 2): the driver keeps them (`old(region, φ, k)`) and sets every level on the first step of a run.

`Euler` is `ρV/Δt` and `ρⁿφⁿV/Δt`. A scheme without a rate also gives its weights, `ddt_weights(::MyScheme, step) = (a₀, (a₁, a₂, ...))` for ∂ρφ/∂t = (a₀ρφⁿ⁺¹ − Σₖ aₖρφₖ)/Δt, which the rates (`ddt!`) combine old levels with; `BDF2` takes backward-Euler weights while `step.history < 2`. A transient algorithm accepts a scheme other than `Euler` through `supports` ([Implementing new algorithms](@ref)). A scheme that keeps the rate of the step before (`keeps_rate(scheme) = true`, `GeneralizedAlpha`) has the driver keep that rate with the old levels and fill the source of each `Time` term once per step with `ddt_source`; the assembly reads it. The midpoint schemes (`CrankNicolson`, `GeneralizedAlpha`) solve the step at tⁿ⁺ᵅᶠ, and the driver ends it by advancing every level to tⁿ⁺¹.

A scheme of several implicit stages is a subtype of `MultistageScheme` and gives coefficients only: `tableau(::MyScheme)` (a `Tableau`: the stage weights, the stage times, the weights of the error estimate and its order), `starting_tableau(::MyScheme)` for the first step of a run, when no rate is known, and `stage_diagonal(::MyScheme)`, the diagonal γ of both. The driver repeats the outer passes at the time of each stage: between stages it keeps the rate of every `Time` term and fills the source of the next one, and the explicitly read fields are predicted from the last stage. An algorithm that `supports` these schemes needs no code for them. At the end of the step, `step_error!` combines the rates with the weights of the estimate (one reduction, so every rank decides the same); a step above `Adaptive(tolerance=...)` starts again from the old levels, which it has not changed.

## State carried between steps
---

State that lives from one step to the next is a field or a `ScalarSpec` of the component: these are saved and restored without code. `similar` and `stored` hold nothing that a later step may rely on. What follows is for the rest.

`snapshot(sim)` copies, and `restore!(sim, s)` puts back, everything a run carries from one step to the next; the checkpoint writer reads the same list. It has two parts, and a component is restart-complete when what it reads before writing in a step is in one of them:

- fields, `XCALibre.Simulate.state_fields(region)`: the cell and face fields of `region.fields`, the old levels the driver keeps, and what a component marks with `XCALibre.Simulate.restart_data!(region, name, field)` where it allocates it (a face flux, gradients an iteration starts from, the running mean of a monitor). Mark only what cannot be rebuilt from the other fields.
- other state, `checkpoint_state(x)` and `restore_state!(x, data)` (from `XCALibre.ModelFramework`, both or neither): a `NamedTuple` of numbers, symbols, tuples and small arrays (a time-step control, the accumulated weight of an average). The driver asks the algorithm, its models, the equations of the region, the boundary conditions and the monitors. A file checkpoint stores it as TOML and reads it back in the types of a newly bound component. Wrap in `BinaryState(x)` what TOML should not hold (an AMG hierarchy, a matrix-sized array) and in `History(x)` state that only grows (a log), which a snapshot holds by length and `restore_history!(x, data)` cuts back.

The clock, schedules, run log and the lengths of the series files are the driver's. `restore!` does not run `start!` again: a restored run continues from its face flux and old levels; it cuts `log.txt`, `residuals.csv` and the monitor files back to their length at the snapshot. `test/gate/restart.jl` checks one case per algorithm, model and time scheme: a snapshot, ten steps, `restore!` and the same ten steps repeat bitwise.

A checkpoint (`Checkpoint(every=...)`) writes the same two parts under `checkpoints/<step>/` (`checkpoints/processor<rank>/<step>/` per rank): each field as an OpenFOAM binary file whose name is that of the field, the rest in `uniform/xcalibre/` with a manifest of the mesh, fields and numerical settings. A run with `restart = LatestCheckpoint()` puts the fields in, runs `start!`, which computes from them what the checkpoint lacks, and puts the whole checkpoint back over it. Decomposed `Output(format=OpenFOAM())` output is a restart source too: its cell fields go in before `start!`, its face flux after; there is no other state, so the first step is backward Euler and the log says so.

## Module organisation
---

Each concern has one home, and a module uses only those above it in the table (`Preprocess` and the mesh readers stand beside them). Look here first for where an operation belongs: a missing one is added to its home, not written where it is needed.

| Module | Remit |
|:-------|:------|
| `XCALibre.Multithread` | How work runs: `foreach_cell`, `foreach_face`, `launch!`, reductions, host and device arrays, work vectors, for every backend. |
| `XCALibre.Mesh` | Geometry and connectivity: cells, faces, patches, periodic and other connections, cell and face groups, mesh checks, reordering and motion. |
| `XCALibre.Fields` | Values on cells and faces: scalar, vector and tensor fields, their broadcasts and algebra, `Pointwise` expressions, units, neural features. |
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

## Key types and structures
---

### Mesh type and  format

The definitions of the data structures used to define `Mesh3` objects is given below. Note that for succinctness only 3D structures are shown since all the 2D structures are identical. The type is only used for dispatching solvers to operate in 2D or 3D. 

```@docs; canonical=false
Mesh3
Node
Face3D
Cell
Boundary
```

To fully characterise how mesh information is represented in XCALibre.jl, it is important to highlight the following "contracts" that are exploited throughout:

* Node, face and cell IDs are the index of their properties in the mesh arrays, e.g. `mesh.face_area[10]` (or `mesh.faces.area[10]`) is the area of the face whose ID is 10, and `mesh.faces[10]` builds that whole `Face3D`. Each property is its own array (`cell_volume`, `face_area`, `node_coords`, ...), so a kernel reads only the arrays it needs. Arrays are 1-indexed as standard in Julia.
* Face normals at boundary faces is always pointing outside the domain e.g. they point in the direction expected in the FVM
* Face normals for internal faces is always pointing in the direction from the ownerCell with the smallest ID to the largest. Since the discretisation loop is cell based, for the cell with the highest ID the direction must be reversed. This information is tracked in `mesh.cell_nsign` (`Int8`, aligned with `mesh.cell_faces`), which stores 1 if the face normal is correctly aligned or -1 if the normal needs to be reversed.
* Boundary faces (e.g. patches) are stored consecutively in the face arrays starting at the beginning of the array followed by all the internal faces.
* Boundary faces are those connected only to 1 `Cell`, thus, for these faces the entry `Face3D.ownerCells` is a 2-element vector with a repeated index e.g. [3, 3]
* Boundary cells only store information for internal faces. This improves performance for the main discretisation loop (cell based) since it can always been assumed that none of the faces will be a boundary face, which are dealt with in a separate loop.


### Field types

Flow variables are fields. A `ScalarField` holds one value for each cell and a `FaceScalarField` one for each face (normally a flux); both have the same structure:

```@docs; canonical=false
ScalarField
```

Vector and tensor fields hold one scalar field for each component:

```@docs; canonical=false
VectorField
```

A field is indexed like an array: `p[i]` is a number, `U[i]` the `SVector{3}` of cell `i`, and an element of a tensor field an `SMatrix{3,3}`. Outside `@maths` functions fields broadcast on any backend, as one kernel for the whole expression, `@. U = H - r*G`, and [`@field`](@ref) makes a formula that is evaluated where it is read, `@field(rho*(nu + nut))`. A formula of names, `@field(:p + :rho*(:U⋅:U)/2)`, is for what is written before the fields exist: a monitor, a source, `sim[@field(...)]`.

## Kernel launches
---

This section and the next are for work on the framework. Models, algorithms and monitors write formulas or the loops `@cells` and `@faces`, and need none of it.

* `foreach_cell(f, field)` and `foreach_face(f, field)` call `f(i)` for every cell or face of `field`, as one kernel on its backend. Write `f` as a `do i` block; the fields it captures reach the kernel without their mesh.
* `launch!(kernel, n, args...)` runs a `KernelAbstractions` kernel over `1:n` on the backend its array and field arguments share; arguments on different backends are an error.
* `surface_sum!(g, result, mesh)` adds `g(f, s, i, j)` (face, outward sign, cell, cell across) over the faces of each cell. The gradients, the divergence and the flux correction of a bounded transport are written with it.
* A kernel that fills a field calls `wrote!(φ)` after it.

The first two reject a captured variable that is reassigned after capture (a `Core.Box`) or a captured mesh, with an error that names it. The workgroup size comes from the run (`Simulation(...; workgroup)`). On a GPU both return before the kernel ends: work on one backend runs in launch order, and a copy to the host or a reduction waits for it. Code that hands device memory to MPI or a raw pointer (PETSc), uses it from another task (CUDA streams are per task), or reads a wall-clock timer, calls `wait_device(x)` first, or times with `device_time(x)`.

### Halo exchanges

On a distributed mesh each rank holds its owned cells and one layer of ghost cells, copies of the cells across its processor faces. Each field records whether its ghost cells hold their owners' values, and an operation that reads a field across faces exchanges them first where they do not. So a model or algorithm needs no exchange of its own:

* `solve!`, `advance!` and the operators exchange what they compute, a vector in one message. A formula of fields whose ghost cells are current is current there too. `div` fills owned cells only and is exchanged when it is read across faces.
* The driver exchanges every cell field of a region before the first iteration, so fields set by hand on owned cells reach the ghosts.
* Global values go through the reductions `global_sum`, `global_max`, `global_min` and `global_any` (one all-reduce each, the identity on a serial mesh), or `allreduce(region, op, x)`; `maximum(φ)` and the integrals of an `@maths` function use them.
* A hand-written kernel that fills a field from the faces of each cell says `wrote!(φ; ghosts=false)`, or calls `exchange!(region, φ)`, which takes a tuple of fields as one message and does nothing on a serial mesh.

### Periodic pairs

Periodic patches join their faces in pairs, held by the mesh: `mesh.connections` gives the owning and partner face of each pair and the motion of the one onto the other (`LinearTransform`: a translation, or a turn about an axis), set by `connect(mesh, [(:a, :b)])`, by `distribute(...; periodic_patches)` or when `Simulation` binds a case with `Periodic(:a, :b)`. A pair is an interior face whose two cells sit on either side of the seam, and every operator treats it so; algorithm and model code does not name periodic types (a coding rule). Across a turn the cell beyond is an `Across` index: `φ[j]` is the value there in the axes of this side, so a face function written for interior faces needs no change; a formula that reads an array of its own at such an index takes `local_index(j)`. A new operator of the framework that needs something else per pair uses `connection_loop!` (`src/Calculate/Calculate_7_connections.jl`) and adds its result to the test *periodic pairs are faces of the whole domain* (`test/gate/operators.jl`).

### Data that follow the mesh

Data computed once from the mesh geometry and kept between steps is registered where it is computed, with `on_geometry!(region, () -> recompute!(...))`. `update_geometry!(sim)` recomputes the mesh geometry after its points move and then runs these functions; what `@maths` functions keep, a wall distance included, is made again too.

## Field output
---

A run holds an `Output` (format, `fields`, schedule `every`, `directory`), given as `Simulation(...; output=Output(format=VTK(), every=Iterations(n)))` (`every=nothing` writes the final state only, `output=nothing` nothing). At each write the driver takes the fields the models declare with `FieldSpec` (`output=true` by default for a field of cells or nodes; `work_field` is not written), passes them through the algorithm's `output_fields(solver, fields)`, keeps the names the `Output` selects and hands them to the format's `write_results`. Schedules (`Iterations`, `TimeInterval`, `AtIteration`, `AtTime`) are kept by the driver; writers hold no clock. A writer sorts its fields by `Fields.location`, `AtCell()`, `AtNode()` or `AtPatch(patch)`. With an adaptive step and a time schedule the step or two before a write are shortened to land on its time.

At the start of its first run a simulation with output on writes `case.json` in the case directory: `describe(sim)` (models, algorithm, schemes, solvers, boundary conditions, fields with their units, run settings, package version and commit, backend, ranks) through the JSON writer of `XCALibre.IOFormats`. `describe(sim)` turns any object into data generically: a new model or condition needs nothing to appear there. Binding over the `log.txt` or `case.json` of another run is an error, unless the run restarts or `Simulation(...; overwrite=true)` is given.

## Extension points: contracts, `describe` and `components()`
---

Each extension point declares its contract next to its abstract type, `contract(::Type{<:AbstractMonitor}) = (required=(), optional=(update!, measure, ...))` (`XCALibre.ModelFramework.contract`): the functions a kind must define and those with a default. `describe(T)` (a method of `DataAPI.describe`, so `using DataFrames` does not clash) reads it and shows which ones a kind defines itself, with the kind's fields, the defaults of its zero-argument constructor and its keywords. `XCALibre.components()` finds the kinds of each extension point among the loaded modules, so a new kind, in XCALibre or in a package, needs no registration; a new extension point adds its abstract type to `EXTENSION_POINTS` in `src/components.jl` and declares its `contract`. `test/gate/conventions.jl` checks that every built-in kind defines its required functions.
