# Contributor Guide
*Guidelines and practical information for contributing to XCALibre.jl*

## Introduction
---  

In time, our ambition is to document the internal API completely, however, this will take some time and it is an ongoing process. Since XCALibre.jl uses a modular approach and the current functionality covers a good portion of the CFD stack, those interested in working with the internal API should be able to work from existing implementations. In this page we provide key information for those users who want to customise, refine, improve, or extend XCALibre.jl.

From its humble beginning as a 1D diffusion example code to explore the features of the Julia programming language (and speed claims which turned out to be true 😄), XCALibre.jl was meant to be shared and used to help students understand the Finite Volume Method and as an entry point to explore the implementation details underpinning CFD. As the code base has grown, this original purpose remains. However, XCALibre.jl is now a more complete CFD software stack which can be used by both researchers and students to test out new ideas, even on complex geometry with acceptable performance. XCALibre.jl will hopefully continue to grow and offer more functionality as it has been the case since work on XCALibre.jl started. In the sharing spirit of open-source software we also welcome code contributions, and we hope to make this process as simple as possible. However, we ask contributors to follow a few guidelines to ensure that we grow XCALibre.jl in a sustainable and maintainable manner.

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
* Each concern has one home that offers its operations: geometry (`Mesh`), field and tensor algebra (`Fields`, e.g. `dev`, `dev2`), launching and reductions (`Multithread`), matrices and linear algebra (`Solve`), discretisation (`Discretise`), gradients, interpolation and face operations (`Calculate`), file and format IO (`IOFormats`), run control (`Driver`). Other code composes them; a missing operation is added to its home, with its contract test.
* A name that joins two concepts is written as their composition (`dev2(G')`, not a `dev2_transpose`); a formula lives in one place; a name that spells out a case (`_internal`, `_boundary_kernel!`) asks for one generic operation that dispatches on the kind. Solver and model code writes equations, field broadcasts and `foreach_cell`/`foreach_face` bodies, not kernels.
* `check_conventions` (run by the CI) counts kernels and mesh connectivity in solver and model code, case names, concern leaks and duplicated one-line formulas; each count has a budget that only goes down.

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
| `XCALibre.Equations` | An equation as an object: `Equation`, `solve!`, `advance!`, `residual!`, `add_flux!`, bounds, `Elimination`, `System`, `StateField`, adjoints. |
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

A field is indexed like an array: `p[i]` is a number, `U[i]` the `SVector{3}` of cell `i`, and `gradU[i]` an `SMatrix{3,3}`. Fields broadcast on any backend, as one kernel for the whole expression, so the algebra of a model or an algorithm is written as such:

```julia
@. U = m.H - m.r*∇p.result
@. nut = k/omega
```

## Kernel launches
---

Code that loops over cells or faces runs as one kernel on the backend of its arguments. Two calls cover most cases:

* `foreach_cell(f, field)` and `foreach_face(f, field)` call `f(i)` for every cell or face of `field`. Write `f` as a `do i` block; the fields it captures reach the kernel without their mesh.
* `launch!(kernel, n, args...)` runs a `KernelAbstractions` kernel over `1:n` on the backend its array and field arguments share (static arrays and ranges carry none; arguments on different backends are an error). Fields passed as arguments are stripped of their mesh, and a `Grad` arrives as its result.

```julia
foreach_cell(nut) do i
    nut[i] = k[i]/omega[i]
end
```

Model, solver and monitor code rarely needs either: a formula of fields is written as one, stored with `@.` or left unstored with [`@field`](@ref) (*Formulas of fields* below).

Both reject a captured variable that is reassigned after capture (a `Core.Box`) or a captured mesh, with an error that names it; the check is resolved from the types, so it costs nothing per launch. The workgroup size comes from the run (`Simulation(...; workgroup)`), so neither call takes a backend or a workgroup. On a GPU both return before the kernel ends: work on one backend runs in launch order, and a copy to the host or a reduction (`sum`, `norm`) waits for it, so solver and model code never synchronises. Code that hands device memory to MPI or a raw pointer (PETSc), uses it from another task (CUDA streams are per task), or reads a wall-clock timer, calls `wait_device(x)` first, or times with `device_time(x)`.

```@docs; canonical=false
launch!
foreach_cell
wait_device
```

### Halo exchanges

On a distributed mesh each rank holds its owned cells and one layer of ghost cells, copies of the cells across its processor faces. A field is current on the ghosts when they hold their owners' values. Where this is restored is a fixed property of each framework operation, so a model or algorithm built from them needs no exchange of its own:

* `solve!` (a vector in one message), `bound!`, `grad!` (after the limiter), `H!`, `inverse_diagonal!`, `reconstruct!` and `advance!` exchange their result; `relax!` is pointwise and needs none.
* The driver exchanges every cell field of a region once before the first iteration, so fields set by hand on owned cells reach the ghosts.
* Face values are described once, in `setup`, and then only named: `φface = bind!(region, face(φ, TVD(VanLeer()); flux=phif, grad=∇φ))`, `interpolate!(φface)`. `φ` is a field or a formula. The scheme is a convection scheme or a mean of the two cells: `Linear()` (the default), `Midpoint()`, `Harmonic()` (a conductivity), `Weighted(w)`, `Smallest()`, or a type of your own with a method of `Discretise.face_value(scheme, face, flux, c)`, `c.φ_owner` and `c.φ_neighbour` the two cells. The conditions are those of `φ`, of another field with `bcs=`, or a formula of face values. Solver and model code never passes a mesh, a region, a scheme or a flux to `interpolate!`; `check_conventions` refuses it.
* A face operation (`interpolate!`, `NormalGradient`) that reads a `Div`, alone or in a formula, first exchanges its result: `div!` fills owned cells only.
* `integrate!`, the coefficients of the case `sources` and what an interface gives a region are exchanged where they are made.
* Field broadcasts and `foreach_cell` run over owned and ghost cells and exchange nothing: current inputs give current results. `div!` and `surface_sum!` exchange nothing either: their cell results are complete on owned cells only.
* Global values go through the reductions `global_sum`, `global_max`, `global_min` and `global_any` (one all-reduce each, the identity on a serial mesh).

A hand-written kernel that fills a field from its cell's faces, followed by a read of that field at a neighbour, calls `exchange!(region, φ)` (or `exchange!(mesh, φ)`) in between. `φ` is a field or a tuple of fields, sent as one message; the call does nothing on a serial mesh. Before adding one, look for the framework operation that does the same work: it already exchanges.

### Formulas of fields

`@.` stores a formula, `@field` does not: the field it makes is evaluated where it is read, as the coefficient of a term, the argument of `face`, `div` or `grad`, the integrand of `surface_integral` and `volume_integral`, or inside another formula.

```julia
S2 = @field 2*magsqr(symm(∇U.result))
μt = @field rhof*(nuf + sigma_k*nutf)
work = bind!(region, div(@field(Uf ⋅ F)))   # ∇⋅(U⋅τ), F the force through each face
fastest = maximum(region, @field norm(U))
@. Pk = min(S2*nut, 10*beta_plus*k*omega)
```

Every operation and call in it is one of values, a number, an `SVector` or an `SMatrix` at each cell or face (`⋅`, `norm`, `symm`, `tr`, your own functions); `$(...)` is computed once instead. Numbers, static vectors, models, laws and fields of one value are constants, in the precision of the fields. Inside the parentheses of a call write `@field(...)`. A formula of names, `@field(:p + :rho*(:U⋅:U)/2)`, is for what is written before the fields exist: a dependency, a monitor.

These are the lazy fields formulas combine with, each with the mesh it needs bound once:

- `NormalGradient(φf)` and `NormalGradient(J; region)`: `|S| ∂φ/∂n` of face values, or of a jump `J` across the faces, a sum of `FaceJump`s with coefficients that may be [`corrected`](@ref) for non-orthogonality and [`balanced_by`](@ref) a pressure.
- `ViscousTraction(∇U, μ)` on the boundary and `StressFlux(stress, ∇U)` through every face.
- `BoundaryCell(φ, mesh)`: the value of the cell beside each boundary face.
- `by_condition(rule, bcs; region, inside)`: a value for the faces of each patch by the kind of its condition, `free = by_condition(!fixes_value, bcs.U; region, inside=true)`.

Fields hold their values only: an operation that needs the mesh takes it from the region or from the bound object it acts through (`Grad`, `FaceView`, `Equation`), and an unbound operation takes it as its first argument.

## Boundary conditions
---

A boundary condition is a type with a field `patch` (the patch name; binding swaps it for the patch) and, usually, `value`, and one required method, its law: `boundary_law(bc, face, data, step)` returns one response per boundary face, `Value(v)`, `Gradient(g)`, `Mixed(w, g, v)`, `DiffusiveFlux(q)`, `Tangential()` or `LaggedValue()`. The framework lowers the response for every term and convection scheme, and takes face values (`face_value`), normal gradients (`normal_gradient`) and boundary mass fluxes (`boundary_flux`) from it; `face` gives `index`, `cell`, `patch_index`, `area`, `normal`, `centre` and `delta`, and `step.time` the time.

The optional functions have defaults (`contract(AbstractBoundary)`, `?check_bc`):

- `dependencies(::Type{<:MyBC}) = (U=:U,)`: the fields the law reads, bound by name at the region and passed in `data`; `setup(bc, patch)` adds per-patch storage that `prepare!(bc, patch, data, clock)` fills at the start of every outer pass; `begin_step!`, `checkpoint_state` and `restore_state!` keep state across steps and restarts.
- `cell_source`, `cell_constraint` and `cell_value` act on the cells next to the patch (wall functions: the `Production` source, the row of a cell, an eddy viscosity); the framework averages them over the faces of each cell. The assembly calls the first two; a model that computes a field calls `cell_values!(φf)` for the third before its face values.
- Traits: `impermeable`, `iswall`, `carries_shear`, `connects`, `fixes_value`, `upwind_biased`, `foam_patch_type` (the OpenFOAM patch type written for the field).
- `specialise(bc, E)` converts the value to the element type of the field; `kernel_view(bc)` gives the device form of what the law reads.

Define these as methods of the framework's functions (`import XCALibre.Discretise: boundary_law, dependencies, setup, prepare!`); a function of the same name in your module is not called. `docs/templates/bc_template.jl` writes a total-pressure inlet this way. Check a condition with the conformance tests:

```julia
using XCALibre.Testing
test_bc(MyBC(:inlet, 1.0))   # contract, law inferred and allocation-free, every lowering, constant solution, Float32
```

A condition of a patch whose faces the mesh connects (`Periodic`) defines `connects(bc) = true` and no law: the operators take the face pairs of `mesh.connections` there (see *Face terms and fluxes*).

A condition on a patch of an `Interface` reads a field of the other region with `dependencies(::Type{<:MyBC}) = (T_other=other_side(:T),)`, one value per face: `data.T_other[face.patch_index]`.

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

`implicit_exchange` is optional: the slope of the flux with the field of the other side, and that of this field with the unknown of its equation (`1/cₚ` for an enthalpy). With it `Monolithic` solves the coupled equations of the regions together; without it the field is exchanged between their solves. A model whose equation is solved so gives `linearise!(m)`, the coefficients that follow the unknown, and `solved!(m)`, what the unknown gives once solved, which returns whether the equation holds with it (`?AbstractModel`); `update!` calls the same two.

The flux a law gives a name with `flux_name` is a column of `InterfaceBalance`. A law that also works at the port of a component says with `sends(law, side)` what a `PortSide` gives, and with `maps(law) = (Averaged,)` that it works at ports only (`FlowPort` in `src/ModelPhysics/4_flow_port.jl`).

## Components

A model without a mesh that is coupled to patches of the regions is an `AbstractComponent` (`?AbstractComponent` has the contract, `docs/templates/component_template.jl` is a template that runs). It has the contract of a model: a parameter struct, `fields`, `setup`, `update!`, `residuals`. Beside them it names its `ports`, which it reads and sets in `update!`:

```julia
struct Pump{T} <: AbstractComponent
    head::T # rise of the total pressure over the density (m²/s²)
end
ports(::Pump) = (:suction, :discharge)
function update!(pump::Bound{<:Pump})
    (; suction, discharge) = pump
    set!(suction; mdot=discharge.mdot)                 # FlowPort(control=:mass_flow)
    set!(discharge; p0=suction.p0 + pump.params.head)  # FlowPort()
end
```

It runs on the host, once per coupling pass before the regions, with the same inputs on every rank. State it keeps between passes is a `ScalarSpec` of its `fields`, which checkpoints keep, or needs `checkpoint_state` and `restore_state!`. `begin_step!` starts a time step, `max_dt` limits it.

A component that needs the faces of a patch rather than averages names the patches among its ports, `ports(c) = (:gas => :liner, :disc => :rim)`. It reads them in `component.patches` and gives data per face with a `PatchFieldSpec`, which a boundary condition reads with [`on_patch`](@ref) among its dependencies; `SurfaceRadiation` is an example. `XCALibre.Testing.test_component` runs a component in a case and checks its contract, that it repeats after `restore!` and that a restart continues it.

## Time-step control
---

Every transient algorithm chooses its time step through one shared `TimeStepControl` (`src/Driver/Driver_11_time_step.jl`), made and called by the driver, so fixed, adaptive (`Adaptive`) and local (`LocalTimeStepping`) time stepping and MPI reductions are implemented once. It composes the `CourantNumbers` of the region (`Driver_10_courant.jl`), the limits of the algorithm and its models, the mode and, for a multi-stage scheme, the `ErrorControl` (`Driver_12_step_error.jl`). An algorithm only lists its constraints:

```julia
courant_criteria((; model, phif, params)::Bound{<:VOFPISO}) = (ConvectiveCo(),
    FluxCo(:interface, @field(abs(phif)); weight=@field(near_interface($(model.flow.alpha))), target=params.max_interface_courant))
time_step_limits(s::Bound{<:FilmPISO}) = (CapillaryLimit(...),)
```

A constraint is one of two kinds, defined next to the solver that needs it:

* `CourantCriterion`: implements `courant_rate!(rate, criterion, model)`, filling the cell rates λ (1/s) such that the cell Courant number is λ·dt. It is held to `mode.max_courant` unless it specialises `target_courant(criterion, mode)`. Most need no type: `FluxCo(name, flux; weight, target)` has the rate ½ w Σ|F_f|/V of a flux given by a formula, which equals the convective rate |U|/Δx for a uniform flow through a uniform cell.
* `TimeStepLimit`: implements `max_time_step(limit, model)`, an upper bound on `dt` applied in every mode, fixed `dt` included (the film capillary limit).

The time-stepping mode comes from the `dt` of `Transient`, or from the `pseudo_time` of the algorithm in a steady run, and is passed by the driver to `time_step_control(solver, mode)`: `nothing` (a number was given: fixed `dt`), `Adaptive(...)`, `LocalTimeStepping`, or any subtype of `XCALibre.TimeIntegration.AbstractTimeStepping` that implements `update_dt!(ctrl, mode, model, iteration)` and sets the new step with `set_time_step!(ctrl, dt)`. The first step is `XCALibre.TimeIntegration.first_step(mode)`, which reads the mode's `initial` field unless specialised.

The control starts from the clock's step (`dt=clock.dt`, so a rebound run continues it); the driver advances the clock by it, shortened under `Adaptive` to land on the next write or on `end_time`; kernels read the step from `StepData(clock)`, an isbits copy of the clock taken by the operation that launches them, never from the `time` of the case, which stays on the host. Under `LocalTimeStepping` the step of the clock, which the implicit terms take, is the `turbulence_dt` rule over the cell steps (`terms_dt`).

Under `Adaptive` the next step is `dt·clamp(min_k(Co_k^target/Co_k), min_shrink, max_grow)`. A `tolerance` adds the factor of the error estimate (`ErrorControl`), and the driver takes a step above it again (`accept_step!`). Explicit algorithms set `explicit(::Type{<:MyAlgorithm}) = true`: the shrink is not clamped, so `dt` never exceeds the stability limit, and `LocalTimeStepping` is allowed (one criterion, then `cell_time_step(dt_control, clock)` holds the per-cell steps). Under a fixed `dt` the Courant numbers are computed only when a `Courant()` monitor reads them. The rates are reduced over owned cells (`global_max` and a volume-weighted `global_sum`), which is the identity on a serial mesh, so the same code runs on serial and distributed meshes. The `Courant()` monitor writes their maximum and volume mean for every criterion; a transient run with output adds it by default.

## Defining and solving equations

Solvers and models describe each transport equation once, at set-up, and bind it with `Equation`; the loop then calls `solve!`. A term without a scheme takes the one in the `Schemes` of the unknown:

```julia
∇p = bind!(region, grad(p))          # same object wherever grad(p) is asked for
U_eqn = Equation(Time(U) + Divergence(phif, U) - ViscousStress(nueff, U) == 0; region)
m = Elimination(U_eqn; region)       # U = H/a_P - r ∇p
p_eqn = Equation(-Laplacian(m.rf, p) == -Source(divHv); region, relaxation=FieldRelaxation(),
    correctors=ncorrectors, grad=∇p)

solve!(U_eqn, -∇p)    # assemble, relax the matrix, solve; returns SolveStats per component
solve!(p_eqn)         # ncorrectors + 1 passes, each with the Corrected() non-orthogonal correction from ∇p refreshed before it
relax!(p_eqn)         # φ ← φ₀ + α(φ - φ₀) from the copy kept by solve!; not with final=true
```

- `Equation(terms == sources; region)` takes the name, conditions, schemes, solver and bindings of its unknown from the region; the other keywords are choices of the algorithm: how the solution is relaxed, how many non-orthogonal corrections follow, which gradient they read. An unknown that is no field of the region (a work field of an algorithm) is given `name`, `bcs`, `schemes` and `solver` itself.
- `mdotf` is the mass flux (kg/s) and `phif` the volume flux (m³/s) through each face in every flow (a moving solid, `PrescribedMotion`, has `phif` alone); an equation of a quantity per unit mass is `Time(rho, k) + Divergence(mdotf, k)`, one of a quantity per unit volume `Time(φ) + Divergence(phif, φ)`. The flow stores the flux that its continuity equation constrains (`conserved_flux(flow)`) and offers the other as a `Pointwise` formula of it. Binding refuses a density with the volume flux, and the mass flux without a density.
- Matrix relaxation: `DiagonalDominance()` (default) raises each diagonal to ``\max(|a_P|, \sum|a_N|)/\alpha``; `MatrixRelaxation()` uses ``a_P/\alpha``; `FieldRelaxation()` leaves the matrix alone and `relax!` blends the solution instead; `nothing` relaxes neither (an equation solved to convergence each time, such as heat conduction).
- `ViscousStress(μ, U)` is ``\nabla\cdot(\mu\nabla U) + \nabla\cdot(\mu(\nabla U)^T)``: the first part is implicit, the second an explicit source computed once per time step from the bound gradient of `U`.
- A coefficient is a field, a number, a 3-vector where a vector is meant, or a function of the unknown: `Laplacian(0.1, φ)`, `Source((0, 0, -9.81))`, `Laplacian(φ -> 1 + φ^2, φ)`, and of several fields `map(f, a, b)`. A diffusion coefficient given in the cells is interpolated to the faces before each assembly, with the conditions of its fields at the boundary. `Time(θ, h)` with a function `θ` is `∂θ(h)/∂t`.
- `ElasticStress(λ, μ, u)` is the divergence of the stress of a linear elastic solid, ``\nabla\cdot[\mu(\nabla u + \nabla u^T) + \lambda(\nabla\cdot u)I]``: an implicit `Laplacian(2μ + λ, u)` and the rest as an explicit face flux. `Traction(patch, t)` gives the force on a patch; it takes `Schemes(gradient=LeastSquares())`.
- An equation of a `TensorField` or `SymmetricTensorField` is one of each component, with a storage they share; its conditions take an `SMatrix{3,3}`.
- The region makes the `grad`, `face` and `div` descriptions into bound objects. Two gradient requests are the same object when they name the same field, gradient scheme and limiter; `grad(φ; limited=false)` is the raw gradient (`NoLimiter()`), and a limited gradient bound after it limits a copy of it.
- Every reader of a gradient calls `refresh!(∇φ)` before it reads it: an equation for the gradients of its terms, a source for its dependencies, a model for those it binds. It computes the gradient from the current field, unless the owner of the field has declared `kept!(∇φ)`, that it calls `grad!(∇φ)` itself each time it changes the field, as the flow solvers do for ∇U (its face values are `momentum.Uf`). So the result does not depend on who bound the gradient first, and `test_algorithm` checks what an algorithm keeps. `kept!(∇φ, ∇ψ) do ... end` keeps gradients that were just computed for the solves inside, and `grad!((∇φ, ∇ψ))` computes several in one loop over the faces.
- A gradient that feeds a face value (a convection correction, a MUSCL state, any ``\phi_P + \nabla\phi \cdot \mathbf{d}``) takes the limiter of its field's `Schemes`: bind it with `grad(φ)` or build it with `Grad(φ, schemes.φ; ...)`. Gradients read only at cells (sources, cross-diffusion, the wall distance, post-processed fields) take what their use needs, often the raw gradient.
- `node(φ)` binds the node values of a cell field (scalar, vector or tensor, a named field or any other such as a gradient) as a `NodeView`; `interpolate!(φn)` fills it, each node the mean of the cells around it, across periodic pairs and ranks (collective on a distributed mesh). Only a per-node normaliser is stored: equal weights need no weight per cell-node pair. Node fields (`NodeScalarField`, `NodeVectorField`, `NodeTensorField`) are written as point data by every writer (VTK) or point fields (OpenFOAM): a writer sorts its fields by `Fields.location`, `AtCell()`, `AtNode()` or `AtPatch(patch)` (values on one boundary patch, such as a `PatchField`: OpenFOAM patch values, a VTK `.vtp` surface). An operation a monitor, model or source needs belongs here, not in the component.
- Errors are raised at bind: more than one `Time` term, a term on another unknown without a mark, `correctors > 0` with an `Orthogonal()` Laplacian or without `grad=`. `relax!` on an equation without `FieldRelaxation()`, or twice without a solve, is an error.
- `residual!(R, eqn)` evaluates ``A\phi - b`` of an equation at the current values without assembling a matrix. A term states its face flux once: `face_coeffs(term, face, P, N, gDiff)` gives the matrix its two coefficients and explicit part, `face_flux(term, face, gDiff)` the same flux evaluated, `cell_coeffs(term, cells, i, ...)` the part of the cell itself.
- `show(eqn)` prints the equation, its schemes, boundary conditions and solver settings, and the residuals of the last solve. `assemble!`, `relax_matrix!` and `linsolve!` run the steps of `solve!` one at a time.

### Explicit integration

`Equation(Time(ρ, φ) + Divergence(mdotf, φ) - Laplacian(Γ, φ) == S; region, integrator=SSPRK3())` binds an equation without matrix, preconditioner or solver settings; `advance!(eqn)` takes the time step in the stages of the integrator, and reads and writes the same fields as `solve!`. The function given to it runs before each stage after the first, to update what the terms read:

```julia
advance!(φ_eqn) do
    flux!(φ_face)       # any flux or property that depends on φ, at the stage
end
```

`FEuler()`, `RK2()` (Heun) and `SSPRK3()` are time accurate and strong-stability-preserving; `RK3()`, `RK4()` and `RK5()` are Jameson's multistage schemes for steady problems. The time step must satisfy the Courant and diffusion limits of the scheme; `dt=` takes an array for a step per cell. An equation is explicit whatever the time scheme of the run, which the other equations keep. A new integrator is a subtype of `AbstractIntegrator` with `stages(integrator)`.

### Bounded transport

`bounds=` says what keeps an unknown admissible, one or a tuple applied in order after each solve or stage: `NeighbourAverage()` (a negative value takes the mean of the positive values around it), a clamp `(lo, hi)` whose limits are numbers or `Pointwise` formulas, and, for an explicit transport, `FluxCorrected(bounds)`, which limits the fluxes themselves and so conserves the quantity:

```julia
α_eqn = Equation(Time(α) + Divergence(ϕ, α; scheme=Bounded(TVD(VanLeer()))) + FaceFlux(ϕr, α) == S; region,
    integrator=FEuler(), bounds=FluxCorrected(LocalExtrema(0, 1)))
advance!(α_eqn)
```

The step takes the upwind flux of the old values and the largest part of what the terms add to it that keeps every cell within the bounds: `(lo, hi)`, or `LocalExtrema(lo, hi)`, the extrema of the cell and its neighbours. `FaceFlux(F, φ)` is a face flux the caller fills, such as an interface compression; it counts as part of the correction. `α_eqn.method.fluxes` holds the flux the step took, from which `VOFPISO` makes its mass flux.

### Explicit terms and coupled systems

A term takes a mark that says how it enters the solve:

- `Explicit(term)` evaluates it at the current values, on the right-hand side: `Time(rho, k) + Explicit(Divergence(mdotf, k)) - Laplacian(Γ, k) == S` keeps an implicit diffusion with an explicit convection.
- `Implicit(term)` marks a term on another scalar unknown, whose schemes and boundary conditions it takes from the region or `bindings`. Solved alone, the equation reads it at the current values; in a `System` it is an off-diagonal block. A term on another field without a mark is an error.

```julia
u_eqn = Equation(-Laplacian(ν, u) + Implicit(Divergence(Sfx, p; scheme=Linear())) == Source(fu); region)
p_eqn = Equation(-Laplacian(ε, p) + Implicit(Divergence(Sfx, u; scheme=Linear())) == Source(fp); region)
system = System(u_eqn, p_eqn; solver=SolverSetup(solver=Bicgstab()))
solve!(system; reference=(p=0.0,))     # SolveStats of each unknown by name
```

`System` stores one block of ``N \times N`` coefficients per pair of neighbouring cells on the sparsity pattern of its equations; `Jacobi()` inverts the diagonal block of each cell, and a distributed mesh solves the same matrix through PETSc. The coefficients of a term are those at the current values: a product of two unknowns is linear in the unknown the term acts on. A system pays where the coupling makes the segregated passes slow or unstable.

`System(eqns...)` without a solver takes `FieldSplit()`: a flexible Krylov method on the unknowns of all equations, scalars and vectors, preconditioned by a solve of each equation in turn with its own settings (`solvers.u`, an approximate one: `rtol=0.1`, `AMG()` for an elliptic equation). It acts through differences of the residuals, so every coupling counts, also those that no matrix holds: a pressure gradient given as a source, the transposed gradient of an elastic stress, a coefficient that follows another unknown.

### Nonlinear equations

`newton!(system)` solves the equations of a `System` by Newton's method on their residuals, time derivatives included. The function given to it sets what the terms read from the unknowns, as that of `advance!` does:

```julia
u_eqn = Equation(-ElasticStress(λ, μ, u) == -Source(∇p.result); region)
p_eqn = Equation(Time(1/M, p) - Laplacian(k, p) == -Source(strain_rate.result); region)
system = System(u_eqn, p_eqn)
newton!(system; rtol=1e-8) do
    grad!(∇p); grad!(∇u)
    foreach_cell(i -> strain[i] = tr(∇u[i]), strain)
    ddt!(strain_rate)
end
```

No derivative is written: the Krylov method takes the action of the Jacobian from differences of the residual, and the matrices of the equations, with their coefficients at the current values, precondition it. So the converged solution does not depend on what the matrices leave out, only the number of iterations does. `Backtracking()` shortens a step that does not reduce the residual, `FullStep()` takes it whole. One equation is a system too: `System(eqn)`.

Where the second unknown depends strongly on the first, as the pressure of a porous solid does on its strain, its matrix needs the part the first solve leaves out (the Schur complement). A term added to the matrix and taken off the residual gives it, `Si(β, p) - Explicit(Si(β, p))`, or the same with a `Laplacian`: it changes the iterations, not the solution. `examples/2D_consolidation.jl` does this.

### Derivatives of a run

With `using ForwardDiff`, a case written as a function of its parameters is differentiated as it is. `value_type` gives the fields, the coefficients and the boundary values the number type of the parameters; the geometry and the clock keep their float type:

```julia
function transport(p)
    D, φ_inlet = p
    # Physics and Configuration built with D and φ_inlet
    Simulation(model, config; time=Steady(iterations=2, stop_when=Converged(1e-8)), output=nothing, value_type=eltype(p))
end
J(p) = sum(abs2, run!(transport(p))[:phi].values)
ForwardDiff.gradient(J, [0.05, 2.0])
```

A dual number never enters a linear solver: each solve is one of the values and one per derivative, `A ∂x = ∂b - ∂A x`, with the same matrix and preconditioner. The residual of the log is the largest of them, so a steady run converges when its derivatives have. [`adjoint_gradient`](@ref) gives the same gradient for one steady equation at the cost of one transposed solve ([`linsolve_transpose!`](@ref)), whatever the number of parameters. With explicit terms (a non-orthogonal mesh, `LinearUpwind`, a limiter) the matrix is not the derivative of the equation: add `using Enzyme`, and [`residual_transpose`](@ref) supplies the exact one by a reverse pass through `residual!`, on the CPU or a GPU (with KernelAbstractions 0.9.48 or later), checked against dual numbers before it is used. `examples/2D_transport_sensitivity.jl` compares both with differences.

A flow has many equations and fluxes that depend on each other. With a [`CellSum`](@ref) or a [`PatchSum`](@ref) as its objective, `adjoint_gradient` differentiates one pass ``w \leftarrow P(w, p)`` of the algorithm itself, from its solved fields and face flux, with each linear solve replaced by one sweep ``x \leftarrow x + D^{-1}(b - Ax)``. This pass has the fixed point of the run, whatever the algorithm and its models, and reaches a few cells only: dual numbers seeded in cells that do not see each other give ``\partial P/\partial w`` as a sparse matrix, and ``(I - \partial P/\partial w)^T\lambda = \partial J/\partial w``, ``dJ/dp = \partial J/\partial p + \lambda^T \partial P/\partial p``. A new model needs nothing for it but what a run in dual numbers needs. A direction through the matrix and through the pass are compared before it is used.

`ForwardDiff.hessian` gives second derivatives the same way. The derivatives are those of the discrete solution, with the linear solves converged: give a transient run a tight `rtol`. Time steps carry none, so an adaptive run is differentiated at the steps it took. Files, monitors, interfaces, `Coupled()`, a `System` and an implicit state are refused.

What code has to hold to be differentiable:

- A number is converted to the type of the values it joins (`eltype(nzval)`, `value_type(φ)`), never to the float type of the geometry (`float_type(mesh)`); type bounds are `<:Real`.
- Local laws (boundary laws, scheme weights, sources, closures) are pure functions of numbers. `sqrt(x)` at `x = 0` has no finite derivative: guard it.
- What a kernel reads comes in as an argument or a captured field, not through hidden state.
- Mixed-precision solves, output files and checkpoints are refused in such a run.

### Several fields as one unknown

A `StateField` holds the conserved fields of a system of conservation laws, `W[i]` the tuple of their values in a cell, and one `Equation` advances them together. This is the equation of the `Godunov` algorithm, ``\partial W/\partial t + \nabla\cdot F(W) - \nabla\cdot F_v(W) = S``:

```julia
W = StateField((; rho, rhoU, rhoE))
F, Fv = InviscidFlux(HLLC(), gas), ViscousFlux(μf, κf, gas)      # `gas` names the primitives and gradients they read
W_eqn = Equation(Time(W) + Divergence(F, W; scheme=MUSCL(VanLeer())) - Divergence(Fv, W) == Source((; rhoU=ρg)); region)
advance!(() -> primitives!(gas, W), W_eqn; dt)                   # `dt` a number or one per cell
```

In a region the equation takes the conditions its fluxes read and the time scheme of the case. An explicit one (`RK2()`, or `integrator=RK2()` given to the equation of a model of your own) is advanced with `advance!`, whose function brings up to date what the fluxes read before each stage after the first; with another the equation is solved at the new time by `solve!(W_eqn)` with the settings `solvers.W`: one linearised step per call, `(V a₀/Δt + ∂R/∂W) δW = -(V ∂W/∂t + R)`, whose matrix is made of the `state_jacobian` of its fluxes. A simplified Jacobian changes how fast the calls converge, not the solution. Sources go by quantity, in the equation or, implicit in their `Sp`, in the case: `sources=(rhoU=..., rhoE=...)`.

A flux of your own holds what it reads. Two methods give it between two cells and at a boundary face, and `riemann_flux` with `Rusanov()` needs only three functions of the law:

```julia
using Adapt
import XCALibre: state_flux, conditions, conserved, physical_flux, wave_speed
struct ShallowWater{H,V,T} <: StateFlux                    # W = (h, hU)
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
```

`state_jacobian` (see `?state_jacobian`) is needed only for a state solved implicitly. `nothing` stands for the gradient a scheme such as `Upwind()` does not read; give the bound `Grad` of the field for `MUSCL`.

## Implementing new convection schemes

A convection scheme gives the face value of the transported field seen from the cell ``P`` of the matrix row, for the flux ``\dot{m}`` leaving ``P``: ``\phi_f = w_P \phi_P + w_N \phi_N + \delta_f``. A new scheme is a singleton type and a few methods (see `?ConvectionScheme`):

- `face_weights(::MyScheme, face, flux) -> (wP, wN)`, required, with ``w_P + w_N = 1``.
- `has_correction(::MyScheme) = true` and `face_correction(::MyScheme, face, flux, c)` for an explicit (deferred) part ``\delta_f``.
- `requires(::MyScheme) = (CellGradient(),)` when the correction reads `c.∇φ_owner` or `c.∇φ_neighbour`; the equation then binds the gradient for the `Divergence` term and refreshes it.

Assembly, explicit face values (`face_value`), the `Bounded` wrapper and boundary faces (upwind values unless a boundary condition has code for the scheme) need nothing more. `docs/templates/scheme_template.jl` writes QUICK this way. Check a scheme with the conformance tests:

```julia
using XCALibre.Testing
test_scheme(MyScheme())      # contract, consistency, assembly, order, Float32, no allocations
```

`XCALibre.Testing` also builds meshes in memory (`test_mesh_2d`, `test_mesh_3d`) and runs the coding rules of the CI on a file or folder (`check_conventions`).

## Implementing new time schemes

The `Time` term of every scheme is assembled by one operator, which calls two functions of the scheme (`XCALibre.Discretise`) per cell:

- `ddt_diagonal(::MyScheme, ρ, vol, step)`: the diagonal coefficient, from `ρ` at the new level, the volume levels `vol` (`new_volume(vol)`, `old_volume(vol, k)`; one value on a fixed mesh) and `step::StepData` (`dt`, `dt_prev`, `history`, the valid old levels).
- `ddt_source(::MyScheme, ρφ_olds, rate_old, vol, step)`: the right-hand side, from the tuple of previous levels `(ρⁿφⁿ, ρⁿ⁻¹φⁿ⁻¹, ...)`, `previous_levels(::MyScheme)` long (default 1, `BDF2` 2): the driver keeps them (`old(region, φ, k)`) and sets every level on the first step of a run.

`Euler` is `ρV/Δt` and `ρⁿφⁿV/Δt`. A scheme without a rate also gives its weights, `ddt_weights(::MyScheme, step) = (a₀, (a₁, a₂, ...))` for ∂ρφ/∂t = (a₀ρφⁿ⁺¹ − Σₖ aₖρφₖ)/Δt, which the rates (`ddt!`) combine old levels with; `BDF2` takes backward-Euler weights while `step.history < 2`. A transient algorithm accepts a scheme other than `Euler` through `supports` (below). A scheme that keeps the rate of the step before (`keeps_rate(scheme) = true`, `GeneralizedAlpha`) has the driver keep that rate with the old levels and fill the source of each `Time` term once per step with `ddt_source`; the assembly reads it. The midpoint schemes (`CrankNicolson`, `GeneralizedAlpha`) solve the step at tⁿ⁺ᵅᶠ, and the driver ends it by advancing every level to tⁿ⁺¹.

A scheme of several implicit stages is a subtype of `MultistageScheme` and gives coefficients only: `tableau(::MyScheme)` (a `Tableau`: the stage weights, the stage times, the weights of the error estimate and its order), `starting_tableau(::MyScheme)` for the first step of a run, when no rate is known, and `stage_diagonal(::MyScheme)`, the diagonal γ of both. The driver repeats the outer passes at the time of each stage: between stages it keeps the rate of every `Time` term and fills the source of the next one, and the explicitly read fields are predicted from the last stage. An algorithm that `supports` these schemes needs no code for them. At the end of the step, `step_error!` combines the rates with the weights of the estimate (one reduction, so every rank decides the same); a step above `Adaptive(tolerance=...)` starts again from the old levels, which it has not changed.

## Implementing new algorithms

An algorithm (SIMPLE, PISO, ...) is the numerical content of one iteration; the driver, `run!(sim)`, owns the loop, the clock, the run log, stops and output. An algorithm is a struct of options, a subtype of `AbstractAlgorithm`, with these methods (from `XCALibre.Driver`; `?AbstractAlgorithm` has the contract):

- `built_on(::Type{<:MyAlgorithm})`: the part of `Physics` it solves (`:flow`, `:energy`).
- `setup(algorithm, state)`: equations and work arrays, built once; returns a `NamedTuple`. `state.model` and `state.config` are the case's `Physics` and `Configuration`; `state.region` is the region the algorithm runs on. Equations, gradients and face views are built with `region=state.region`: they then share the run's mesh and clock, and the run log records the equations.
- `max_outer_loops(::Type{<:MyAlgorithm})`, optional: 1 for an algorithm that advances its own state on each pass, so `Transient(outer_loops=2)` is refused when the simulation is built.
- `supports(::Type{<:MyAlgorithm}, scheme)`, optional: time schemes other than `Euler` that a transient algorithm accepts, e.g. `supports(::Type{<:MyAlgorithm}, ::CrankNicolson) = true`. Any other scheme, and `CrankNicolson` in a steady run, is refused when the simulation is built.
- `start!(solver)`, optional: what the first iteration reads, on the first run of a simulation (a later run continues). The driver calls the models' `start!` first (the energy model sets `he` from `T`) and, after the algorithm's, `derived!` of every model whose derived fields (its predicted cell fields with `solved=false`, `nut`) the case did not give all, then the algorithm's `derived!`.
- `iterate!(solver)`: the equations of one outer pass. `solver.params` is the algorithm; the other properties of `solver` are what `setup` returned.
- `derived!(solver)`, optional: what follows from the solved fields and the models at the end of a step (the effective viscosity).
- `slots(::Type{<:MyAlgorithm})`, optional: where the models of the region are updated. The driver updates them around `iterate!`: `BeforeFlow()` at the start of a pass, before the boundary data is prepared; `AfterCorrection()` at its end, when the fluxes satisfy continuity (energy); `AfterFlow()` at the end of a step (turbulence), followed by `derived!(solver)`. These are the default; an algorithm that adds a slot inside its pass (`AfterPhase()` of `VOFPISO`) calls `update_models!(solver, slot)` there. `closes_pass(::Type{<:MyAlgorithm}) = true` ends every pass as a step ends, for an algorithm whose next pass reads what the models made.
- `residuals(solver)`, optional: normalised residuals of an algorithm that calls no `solve!`; equations solved with `solve!` are logged without it.

The driver starts each time step (`begin_step!`): it advances the clock, shifts the old levels and, under a scheme with a predictor (every one above first order), extrapolates to the evaluation time from the second step on every field a model declares predicted (`FieldSpec`, `predicted=true` by default, checked against its sign or its `range`) and what the terms of the equations read explicitly: the flux of a `Divergence`, a stored diffusivity, the gradients of the schemes. A midpoint scheme predicts from the values of the last two solves, not from φⁿ, and predicts every unknown it advances too: the advance φⁿ⁺¹ = 2φⁿ⁺¹ᐟ² − φⁿ carries oscillations that explicit terms would amplify. After the last pass of a midpoint step it advances each level to tⁿ⁺¹ (ρφ for a `Time` term with a density) and calls `advanced!` (by default `derived!`). A second `run!(sim)` continues the history; `rebind!` starts it afresh.

`XCALibre.Simulate.old(region, φ)` is the value of `φ` at the start of the step, before prediction, and `old(region, φ, k)` the value `k - 1` steps before: made when first asked for and kept by the driver in a transient run. The old levels an `Elimination` reads (below) are kept this way.

A model that needs the rate of a quantity it reads explicitly binds it at setup with `XCALibre.Equations.rate`: `dpdt = rate(p; region, result)` keeps `old(p)` and `ddt!(dpdt)` fills `result` with the scheme of the Time term; a derived rate, `rate(; region, result)`, is evaluated by `ddt!(r, q, q0)` from the model's own `q` and `q0`. Under `GeneralizedAlpha` the rate the step before ended with is the old level of `result`; in a steady run the rate is zero and nothing is kept. `integrate!(r, target)` is the inverse: it sets the bound quantity so that its rate is `target` (`CPISO` predicts ρ from continuity this way).

`docs/templates/algorithm_template.jl` writes a small conduction algorithm this way. Give it in `Configuration(algorithm=MyAlgorithm(), ...)`, run `sim = run!(Simulation(model, config; time))` and read `sim.status` and `sim.log`. Check an algorithm with the conformance tests:

```julia
using XCALibre.Testing
test_algorithm(MyAlgorithm(), () -> cavity_case(transient=true); outer_loops=(1, 2))
```

An iteration is written with the operations of the framework, not kernels or mesh connectivity:

- The matrix of a solved equation: `diagonal(eqn)` (a_P), `row_sum(eqn)` (a_P + Σ a_N), `neighbour_sum(eqn, φ)` (Σ a_N φ_N) and `rhs(eqn)` (b), lazy cell fields (`src/Solve/Solve_2_matrix_views.jl`). `H!(H, eqn)` (H/a_P) and `inverse_diagonal!(r, eqn)` (V/a_P) are compositions of them.
- Equations solved together by a preconditioned Krylov method (`src/Solvers/Solvers_1_Coupled.jl`): `AssembledSystem(eqn)` keeps the matrix of an equation bound with `preconditioner=Own()` for `product!(y, system, φ)` and for repeated `solve!(system)` from zero, and `flexible_solve!` (`src/Solve/Solve_1_flexible.jl`) takes a function that gives a direction and its image, so its preconditioner may be such solves.
- Equations of several meshes solved together (`src/Equations/Equations_15_coupling.jl`): `JointSystem(equations, exchange!; memory)`, `exchange!(b, k, sign)` adding to the rows of equation `k` what the unknowns of the others give, is assembled with `assemble!(j)` and solved with `solve!(j, residuals; rtol, itmax)`, each equation with its own settings as the preconditioner. The driver builds one for the interfaces of `Monolithic`.
- A pressure–velocity coupling: `m = Elimination(U_eqn; region, memory, consistent)` is the velocity in terms of the pressure, `U = H/a_P - r∇p`. A pass solves the momentum equation, then `eliminate!(m)` (r = V/a_P, or the coefficient of SIMPLEC), `flux!(ϕ, m)` (the flux of H/a_P, with the old flux each face keeps under a `FluxMemory`), a solve of `-Laplacian(m.rf, p) == -Source(div_ϕ.result)`, `add_flux!(ϕ, p_eqn)` and `correct!(U, m, p_eqn)`; the equation of a flow's pressure knows the conditions of `U`, which fix the flux on their patches (another unknown takes `velocity=`). `SIMPLE`, `PISO`, `CSIMPLE` and `CPISO` share one corrector written with them, `correct_pressure!`; `VOFPISO` and `DriftFluxPISO`, each with its own motion of the volume fraction, share one `piso_step!` of the mixture; `Coupled` and `FilmPISO` use the same parts.
- `add_flux!(F, eqn)` adds the face flux of the unknown of a solved equation, that of all its Laplacian and Divergence terms as the matrix balances them (per cell Σ_f = Aφ - b): the non-orthogonal correction as last assembled, the pairs of connections and the boundary laws. `NormalGradient(φf)` is (φ_N - φ_P)·gDiff per face, a lazy field.
- Sums over the faces of each cell: `surface_sum!(g, result, mesh; op=+, init=zero, boundary=g, pair=nothing)` reduces `g(f, s, i, j)` (face, outward sign, cell, cell across) over the interior and then the boundary faces of each cell, `boundary` in its place on boundary faces and `pair(side)` on the faces of a connection; `result` and `g` may be tuples, `op=(max, min)` with `init=identity` gives neighbour extrema. `Grad`, the divergence and the flux correction of a bounded transport are written with it. `r = Reconstruction(mesh; region)` holds the inverse normal matrices of the cells, and `reconstruct!(r, U, flux)` is the least-squares cell vector of a face flux.
- `Multithread.sum2(f, g, a, b)` is two sums in one reduction (one device synchronisation), as `residual` uses.
- `restart_flux(solver)` names the face flux written with the results so that they restart a run exactly (`solver.flux`), `nothing` for an algorithm without one.

Periodic patches join their faces in pairs, held by the mesh: `mesh.connections` gives the owning and partner face of each pair and the motion of the one onto the other (`LinearTransform`: a translation, or a turn about an axis), set by `connect(mesh, [(:a, :b)])`, by `distribute(...; periodic_patches)` or when `Simulation` binds a case with `Periodic(:a, :b)`. A pair is an interior face whose two cells sit on either side of the seam, and the operators (assembly, interpolation, gradients, fluxes, node values) treat it so. Across a turn the cell beyond is an `Across` index: `φ[j]` is the value there in the axes of this side, so a face function written for interior faces needs no change; a formula that reads an array of its own at such an index takes `local_index(j)`. The test *periodic pairs are faces of the whole domain* (`test/gate/operators.jl`) compares each operator on a part of a domain with the whole; a new operator adds its result there. Algorithm and model code does not name periodic types (a coding rule): face values of any convection scheme, pairs included, come from a bound `face(φ, scheme; flux, grad)`; differences of the two cells of a face from `NormalGradient`, of a field or of a jump; anything else per pair from `connection_loop!` (`src/Calculate/Calculate_7_connections.jl`).

Data computed once from the mesh geometry and kept between steps (wall distance, a filter width, zone masks) is registered where it is computed, in `setup` or a model's `initialise`, with `on_geometry!(region, () -> recompute!(...))`; a model's `initialise` receives the region as the keyword `region`. `update_geometry!(sim)` recomputes the mesh geometry after its points move and then runs these functions, so nothing derived from the old points is left behind.

## Field output

The driver writes the results. A run holds an `Output` (format, `fields`, schedule `every`, `directory`), given as `Simulation(...; output=Output(format=VTK(), every=Iterations(n)))` (`every=nothing` writes the final state only, `output=nothing` nothing). At each write the writer takes the region's output list, the `name => field` pairs registered with `XCALibre.Simulate.output!(region, name, field)` in order, passes it through the algorithm's `output_fields(solver, fields)`, keeps the names the `Output` selects and hands it to the format's `write_results`. The fields of the models are those they declare with `FieldSpec` (`output=true` by default; `work_field` is not written). An algorithm adds a work field, or one derived at write time, in `output_fields` (the film's wetting field `w`). Schedules (`Iterations`, `TimeInterval`, `AtIteration`, `AtTime`) are kept by the driver as the next iteration or time they are due, tested by one function, `due!`; writers hold no clock. Writers name the files by the time in a transient run and by the iteration in a steady one, where the driver passes `time = nothing`. After each write the driver calls `add_to_collection!(writer, step, time)`: the VTK writers keep `results.pvd` (`results.vtk.series` for legacy 2D `.vtk`). `VTK(binary=true)` and distributed meshes use `VTKBinaryWriter` (one piece per rank, `.pvtu` on rank 0). With an adaptive step and a time schedule the driver sets `clock.land` to the next write time and the controller's `landed_step` shortens the step or two before it; `ctrl.dt` keeps the controller's own step.

At the start of its first run a simulation with output on writes `case.json` in the case directory: `describe(sim)` (models, algorithm, schemes, solvers, boundary conditions, fields with their location, solving equation, bounds and range, run settings with the case directory relative to the working directory, package version and commit, backend, ranks; shown in the REPL as a summary) through the JSON writer of `XCALibre.IOFormats` (`write_json`, plain data only). `describe(sim)` turns any object into data generically (type name and fields, arrays and fields summarised): a new model or condition needs nothing to appear there. Binding over the `log.txt` or `case.json` of another run warns, unless the run restarts or `Simulation(...; overwrite=true)` is given.

## Extension points: contracts, `describe` and `components()`

Each extension point declares its contract next to its abstract type, `contract(::Type{<:AbstractModel}) = (required=(fields, update!), optional=(setup, slot, ...))` (`XCALibre.ModelFramework.contract`): the functions a kind must define and those with a default. `describe(T)` (a method of `DataAPI.describe`, so `using DataFrames` does not clash) reads it and shows which ones a kind defines itself (a method taking the kind, `Type{<:Kind}` or `Bound{<:Kind}` in any argument), with the kind's fields, the defaults of its zero-argument constructor and its keywords. `XCALibre.components()` finds the kinds of each extension point among the loaded modules, so a new kind, in XCALibre or in a package, needs no registration; a new extension point adds its abstract type to `EXTENSION_POINTS` in `src/components.jl` and declares its `contract`. `test/gate/conventions.jl` checks that every built-in kind defines its required functions.

## Implementing new monitors

A monitor (`FieldAverage`, `Probe`, ...) computes something from a region during a run: a field written with the results, a time series, or both. It is written as a model is: a parameter struct, a subtype of `AbstractMonitor`, whose `fields`, `dependencies` and `setup` say what it owns, reads and builds, and functions of the `Bound` made from them, at least one of `update!`, `row` and `table`. `?AbstractMonitor` has the contract.

```julia
struct FlowRate <: AbstractMonitor
    patch::Symbol
end
row(m::Bound{FlowRate}) = (flow=surface_integral(m.region, 1, m.params.patch; weight=MassFlux()),)
```

Many need no type: `SurfaceAverage`, `SurfaceIntegral`, `VolumeAverage`, `VolumeIntegral`, `FieldMinMax`, `FieldAverage` and `FieldRMS` take a formula of names, `VolumeIntegral(@field(2*:nu*magsqr(symm(grad(:U)))); name="dissipation")`. One of your own is written with the same parts as a model: `dependencies` names what it reads, a field `:p`, a gradient `grad(:U)`, face values `face(:U)` or a formula of them; `setup` binds the formulas, and `row` or `update!` evaluates them. A running mean is a subtype of `AbstractAccumulator` whose `add_sample!` moves its fields by the weight of a sample: the window, the time weights and the checkpoint are the framework's.

```julia
struct TotalPressureLoss <: AbstractMonitor
    inlet::Symbol
    outlet::Symbol
end
dependencies(::TotalPressureLoss) = (p₀=face(@field(:p + (:U⋅:U)/2)),)
row((; region, params, p₀)::Bound{TotalPressureLoss}) =
    (loss=surface_average(region, p₀, params.inlet; weight=MassFlux()) - surface_average(region, p₀, params.outlet; weight=MassFlux()),)
```

- `update!(m::Bound{<:MyMonitor})`: called when the schedule fires; an accumulating monitor (`accumulates(::Type{<:MyMonitor}) = true`) is called every step of its window.
- `row(m)`: a `NamedTuple` of numbers, one line of its time series each time the schedule fires; `row_units(m)`: the `SI.Dimension` of its entries by name, which label the header (`Fx [N]`) and `describe(sim)`; not collective.
- `table(m)`: `label => column` pairs (a sample of the cells, as `Sample` writes), written by the driver to `postProcessing/<name>/<step>.csv`; every rank calls it, the columns are read on rank 0 (`gather(v, mesh)` collects the owned values of a cell array there in the serial cell order).
- `outputs(m)`: `name => field` pairs written with the results, by default the fields it declares with `output=true`.
- `finish!(m)`: at the end of each run, before the final write.
- State: a `ScalarSpec` among its `fields` is checkpointed, and every field of an accumulating monitor; anything else through `checkpoint_state(m)` and `restore_state!(m, data)`.

When it is taken and where its series goes is no concern of a monitor: `every`, `start`, `stop`, `name` and `format` are keywords every monitor constructor takes, and make a [`Recorded`](@ref) of it. A constructor with keywords of its own passes the rest on, `MyMonitor(field; level=0.5, schedule...) = Recorded(MyMonitor(field, level); schedule...)`. A monitor holds no clock and tests no iteration count. Every rank calls `update!` and `row`: reduce over ranks with `allreduce(region, op, x)`, and use `is_root(region)` or `broadcast(region, x; root=1)` for host work done on one rank. The same three helpers serve models and sources. `docs/templates/monitor_template.jl` is a small monitor; check one with

```julia
using XCALibre.Testing
test_monitor(MyMonitor(:p; every=Iterations(2)), () -> cavity_case(transient=true))
```

## Implementing new sources

A source adds `S = Su + Sp·φ` (per unit volume) to the equation of the solved field it is given under
(`Physics(sources = (φ = (src,),))`; `?AbstractSource` has the contract). Most sources need no type: a formula of names, `@field(...)`, or
`LinearSource(Su, Sp; group)` with two of them (user guide, *Sources*). A pointwise source is a struct, a subtype
of `AbstractSource`, with

- `source(src, cell, data, step)`: required. `(Su, Sp)` in cell `cell`, run inside the assembly kernel, so it is
  type-stable and allocates nothing; `step.time` and `step.dt` are the time. `Sp ≤ 0` (checked): a positive `Sp`
  belongs in `Su`, lagged. On a vector field `Sp` is a number, a vector (one coefficient per component) or a 3×3
  matrix, whose diagonal is implicit and the rest explicit (the Coriolis force of a rotating zone).
- `dependencies(::Type{<:MySource})`, optional: the fields it reads by local name, `(rho=:rho, gT=grad(:T))`, read
  as `data.rho[cell]`, `data.gT[cell]`; a gradient the algorithm binds is shared, else the source binds and refreshes its own. `data.centre` holds the
  cell centres.
- `units(::Type{<:MySource})`, optional: the dimensions of its parameters, so they may be given with units.

A field `group` whose type is a parameter restricts the source to a cell group: the user gives the group's name, bind
replaces it by the group's index and the source contributes nothing outside the group. An `AbstractFieldSource`
instead fills a whole cell field with `update!(src, S, data, clock)` before each assembly, for work done in batches.
A source that is a shorthand for others binds as them through `Equations.bind_source(src, region, b, φ, N)` (a
rotating zone binds as its Coriolis source) and may add sources to other equations through
`Simulate.implied_sources(src, models, name)` (its rothalpy work on the energy equation); one that moves the frame of
its cells sets `Simulate.moves_frame(src) = true` and gives the frame flux of its faces with
`Simulate.frame_flux!(flux, src, mesh)`, which every flux built through a `FaceView` of the velocity subtracts.
`docs/templates/source_template.jl` writes a small source; check one with

```julia
using XCALibre.Testing
test_source(MySource(...); field=:T)      # inferred, allocation-free, Sp ≤ 0, binds and assembles
```

## State carried between steps

`snapshot(sim)` copies, and `restore!(sim, s)` puts back, everything a run carries from one step to the next; the checkpoint writer reads the same list. It has two parts, and a component is restart-complete when what it reads before writing in a step is in one of them:

- fields, `XCALibre.Simulate.state_fields(region)`: the cell and face fields of `region.fields`, the old levels the driver keeps, and what a component marks with `XCALibre.Simulate.restart_data!(region, name, field)` where it allocates it (a face flux, gradients an iteration starts from, the running mean of a monitor). Mark only what cannot be rebuilt from the other fields.
- other state, `checkpoint_state(x)` and `restore_state!(x, data)` (from `XCALibre.ModelFramework`, both or neither): a `NamedTuple` of numbers, symbols, tuples and small arrays (a time-step control, the accumulated weight of an average, the step stamp of a Crank–Nicolson term). The driver asks the algorithm (each part `setup` returned), the equations of the region and the monitors. A file checkpoint stores it as TOML and reads it back in the types of a newly bound component. Wrap in `BinaryState(x)` what TOML should not hold (an AMG hierarchy, a matrix-sized array) and in `History(x)` state that only grows (a log), which a snapshot holds by length and `restore_history!(x, data)` cuts back: it is written through the binary hook `write_binary(io, x)`/`read_binary(io, like)`, by default the `Serialization` standard library.

The clock, schedules, run log and the lengths of the series files are the driver's. `restore!` does not run `start!` again: a restored run continues from its face flux and old levels; it cuts `log.txt`, `residuals.csv` and the monitor files back to their length at the snapshot. `test/gate/restart.jl` checks one case per algorithm, model and time scheme: a snapshot, ten steps, `restore!` and the same ten steps repeat bitwise.

A checkpoint (`Checkpoint(every=...)`) writes the same two parts under `checkpoints/<step>/` (`checkpoints/processor<rank>/<step>/` per rank, whole local arrays with ghost cells): each field of `state_fields` as an OpenFOAM binary file (its name is the file name, so names are unique in a region), the rest in `uniform/xcalibre/` with a manifest of the mesh, fields and numerical settings. A run with `restart = LatestCheckpoint()` puts the checkpoint's fields in, runs `start!` (which then computes from them only what the checkpoint lacks) and puts the whole checkpoint back over it through `restore!`. Decomposed `Output(format=OpenFOAM())` output is a restart source too: its cell fields go in before `start!`, its face flux after; there is no other state, so the first step is backward Euler and the log says so. `test/gate/restart.jl` also splits each run with a checkpoint into two simulations: the second one's snapshot after restart equals the first one's at the checkpoint, and it ends with the fields, `residuals.csv`, monitor files and log lines of the straight run.

## Implementing new models

A model is a parameter struct (plain data, `<: AbstractModel`) and four pieces: the fields it owns, the names it reads, a `setup` that builds its equations once, and an `update!` that solves them. The framework allocates the fields, gives them boundary conditions, old levels, output and checkpoints, and calls `update!` at the model's slot in each pass of the algorithm. `?AbstractModel` lists the contract; `docs/templates/model_template.jl` (a model that reads the flow) and `docs/templates/pde_template.jl` (an equation solved alone, no flow or material) are working starting points, run in CI. This section reads Wilcox's k-ω model (`src/ModelPhysics/Turbulence/RANS_kOmega.jl`) piece by piece.

### Parameters

```julia
@kwdef struct KOmega{T} <: AbstractRANSModel
    beta_plus::T = 0.09
    alpha1::T = 0.52
    beta1::T = 0.072
    sigma_k::T = 0.5
    sigma_omega::T = 0.5
end
```

Only numbers and other plain data: no fields, no mesh. `units(::Type{<:MyModel})` gives the SI dimensions of dimensional parameters (`(D=SI.kinematic_viscosity,)`); `SI` holds the named dimensions, and `*` and `^` combine them.

### Fields it owns

```julia
fields(::KOmega) = (
    k = FieldSpec(ScalarField; units=SI.specific_energy, bounds=NeighbourAverage()),
    omega = FieldSpec(ScalarField; units=SI.frequency, bounds=NeighbourAverage()),
    nut = FieldSpec(ScalarField; units=SI.kinematic_viscosity, solved=false),
    nutf = FieldSpec(FaceScalarField; units=SI.kinematic_viscosity, solved=false),
)
```

`FieldSpec(F; solved=true, bounds=nothing, output=true, predicted=true, units=nothing)`. A solved field needs boundary conditions, a solver and schemes in the case's `Configuration`, under its name. A derived field (`solved=false`) is computed from others. `output=false` keeps a work field out of the results; it is still checkpointed when it carries state. Two models may not own the same name: `Scoped(:a, model)` renames what a model owns (`k` becomes `k_a`).

### What it reads

```julia
dependencies(::Type{<:KOmega}) = (:U, :nuf, :rho, :rhof, :mdotf)
```

Names in the region's registry (the table below). `(Uf = :U,)` reads `U` under another name. A read of a field another model solves later in the same pass sees the previous pass and warns at bind; `lagged(:name)` declares that on purpose.

### `setup`: once, when the simulation is built

```julia
function setup(model::KOmega, state)
    (; k, omega, nut, nutf, nuf, U, rho, rhof, mdotf, region) = state
    (; beta1, alpha1, sigma_k, sigma_omega) = model
    Pk, Dk = ScalarField(mesh(region)), ScalarField(mesh(region))
    ∇U = bind!(region, grad(U))
    S2 = @field _S2(∇U.result)
    Pω, Dω = @field(rho*alpha1*S2), @field(rho*beta1*omega)
    μk, μω = @field(rhof*(nuf + sigma_k*nutf)), @field(rhof*(nuf + sigma_omega*nutf))
    k_eqn = Equation(Time(rho, k) + Divergence(mdotf, k) - Laplacian(μk, k) + Si(Dk, k) == Production(rho, Pk); region)
    ω_eqn = Equation(Time(rho, omega) + Divergence(mdotf, omega) - Laplacian(μω, omega) + Si(Dω, omega) == Source(Pω); region)
    (; k_eqn, ω_eqn, Pk, Dk, S2, ∇U, nutface=bind!(region, face(nut; buffer=nutf)))
end
```

`state` holds the model's own fields, its reads and `region`. `setup` returns a `NamedTuple` of what `update!` uses; it allocates no field the model owns, and can run again at any time (a restart, a rebuilt mesh), so state that lives from one step to the next belongs in a field or in `checkpoint_state`.

- `Equation(terms == sources; region)` binds an equation to the region: it takes the conditions, solver and schemes of its field from the case and is logged under that name. `Time(rho, k) + Divergence(mdotf, k)` is the rate and convection of a quantity per unit mass, `∂(ρk)/∂t + ∇·(ṁk)`, in every flow: `rho` and `mdotf` are the density and the mass flux, whether they vary or not. Terms: `Time`, `Divergence`, `Laplacian`, `Si` (implicit linear source), `Source`, `Production`.
- `@field formula` is a coefficient given by other fields, evaluated where an equation reads it: no storage and no loop. Store a coefficient only when something else writes it (wall functions set `Pk`) or it must be read before a solve changes its operands (`Dk` reads ω before ω is solved).
- `bind!(region, grad(U))` and `bind!(region, face(nut; ...))` are operators the region refreshes: gradients and face values with the right boundary treatment, on every backend and on many ranks.
- The face values a gradient computes on the way live only inside `grad!`: they share one face array per region. A model that reads them afterwards names its own, `grad(k; buffer=kf)`.

### `update!`: each pass, at the model's slot

```julia
function update!(model::Bound{<:KOmega})
    (; omega, nut, rho, k_eqn, ω_eqn, ∇U, S2, Pk, Dk) = model
    (; beta_plus) = model.params
    refresh!(∇U)
    @. Pk = nut*S2
    @. Dk = rho*beta_plus*omega
    solve!(ω_eqn)
    solve!(k_eqn)
    derived!(model)
end

function derived!(model::Bound{<:KOmega})
    (; k, omega, nut, nutface) = model
    @. nut = k/omega
    face_viscosity!(nutface)
end
```

A `Bound` model reads its fields, reads, `setup` parts (by name) and parameters (`model.params`). A broadcast of fields is one loop on their backend (CPU threads, GPU, each rank); no kernels, loops or mesh connectivity in model code. `solve!` assembles, solves, bounds and exchanges. `face_viscosity!` interpolates an eddy viscosity to the faces and applies its wall functions. `derived!` computes the derived fields from the solved ones; the driver also calls it at start-up unless the case gave them.

Optional: `slot` (or `At(slot, model)` in a case) moves the update (default `AfterFlow()`); `Every(n, model)` updates every `n` steps; `max_dt(model::Bound)` limits a transient step; a number carried from step to step is a `ScalarSpec` field (checkpointed with the others), other state goes through `checkpoint_state(model::Bound)`/`restore_state!`; `begin_step!` and `residuals`.

### Registry names

What a model can list in `dependencies`, by the part of the case that provides it:

| Provider | Names |
|---|---|
| flow (`flow=`, the algorithm) | `U`, `Uf`, `p`, `pf`, `mdotf` (mass flux, kg/s), `phif` (volume flux, m³/s); VOF and mixture: `p_rgh`, `alpha`, `alphaf` |
| material | `nu`, `nuf`, `rho`, `rhof`; `IdealGas`: `cp`, `gamma`, `gammaf`, `Pr`, `R`; `ConductingSolid`: `rho`, `cp`, `rhocp`, `rhocpf`, `kappa`, `kappaf` (not for an `Orthotropic` conductivity: `face_conductivity(material, mesh)`); `TwoPhaseMixture` with `kappa`: `kappa` |
| algorithm | `mueff` (CSIMPLE, CSIMPLEC, CPISO), `gradU`, `gradp` |
| turbulence | `nut`, `nutf`; k-ω family: `k`, `omega`; SST and LKE: `y` (wall distance); LKE: `kl`; KEquation: `k` |
| energy | `he`, `T` (enthalpy or internal energy); `rhoE`, `T` (total energy); `T` (conduction); `T`, `Tf`, `he`, `rhoh`, `kappaf` and, where a phase melts, `f_l`, `alpha_solid` (two-phase flow); `T`, `Tf`, `kappaf` (incompressible flow); `kappaf` also with total energy |
| your models | the names of their `fields` |

`describe(sim)` lists the registry of a bound simulation, with each read and the pass it sees.

### A learned model

A model whose `update!` runs a network reads its inputs through a `FeatureBuffer` made in `setup` and writes the
owned cells of its field; `docs/templates/learned_model_template.jl` is one:

```julia
setup(m::LearnedViscosity, state) = (; X=FeatureBuffer(state.region, m.features))
function update!(m::Bound{<:LearnedViscosity})
    (; X, nut_ml, region) = m
    pack!(X)                                         # one gather on the device
    owned(region, nut_ml) .= vec(m.params.network(X.data))
    exchange!(region, nut_ml)                        # a broadcast exchanges nothing
end
```

The matrix has a column per owned cell, so the lengths match on any number of ranks, and no array leaves the
device. `Sample(m.features; targets=(:nut,))` writes the training data from the same list, so training and inference
read the same features. The template passes `test_model` on 1 and 2 ranks.

### Testing

```julia
using XCALibre.Testing
test_model(MyModel())                                          # a model alone, on ModelLoop
test_model(MyModel(), () -> cavity_case(models=(MyModel(),)))  # a model reading the flow
```

`test_model` checks the declarations, runs the case, and checks that state is restart-complete (G1): after a few steps, taking a snapshot, rebuilding every `setup` (`rebind!`) and restoring the snapshot repeats the following steps bit for bit. `check_conventions("src/MyModel.jl")` checks the coding rules.

A model wrapped as `Scoped(:water, model; reads=(:U,))` owns its fields under suffixed names (`k_water`); the boundary conditions and sources of those fields read the names the model reads, under the same scope, with no change to their code.

### Models that act on other equations

A model gives sources to the equations of other components with `sources(model, physics)`, keyed as the `sources` of
`Physics`, so the user lists the model alone. `ProportionalTo(:q, c)` is `c` times a field the model computes:

```julia
XCALibre.ModelFramework.fields(::Heater) = (q=FieldSpec(ScalarField; solved=false),)
XCALibre.ModelFramework.sources(::Heater, physics) = (T=ProportionalTo(:q),)
```

A model that works on the surface of a two-phase flow (`examples/laser_ray_tracer.jl`) has three operations, which run on
every backend, on the storage `facets = interface_facets(region)` made in its `setup`:
`interface_facets!(region, facets, alpha, grad_alpha)` lists the pieces of the surface in the cells of this rank,
`gather!(region, facets)` gives every rank the whole list, and `sum_by_cell!(q, cell, value)` adds a list of values to
their cells in an order that depends on neither threads nor ranks.

```@docs; canonical=false
interface_facets
interface_facets!
gather!
sum_by_cell!
```

## Implementing new material laws

A material property that varies is a law: a struct `<: AbstractLaw` that declares the fields it reads and is called pointwise, `law(x...)`, in the precision of `x`. The material evaluates it in every cell (`foreach_cell`) and keeps the constants of a property given as a number as `ConstantScalar`, so a constant-property case does not change.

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

Any property of `ConductingSolid` (`rho`, `cp`, `kappa`) and the viscosity and `cp` of `IdealGas` take a law. A law of `cp` defines the energy `he = ∫cₚ dT` (`integral`, by default Gauss-Legendre quadrature in `ln T`) and its inverse (`inverse_integral`, Newton on the integral), which the energy model, the conditions of `T` and the compressibility read. Check a material with laws with

```julia
test_material(ConductingSolid(rho=8000.0, cp=AffineCp(400.0, 0.2), kappa=15.0))
```

which evaluates the laws in `Float64` and `Float32`, runs `update!` of the material on a small mesh, and checks that `temperature` inverts `enthalpy` and that `specific_heat` is its derivative.
