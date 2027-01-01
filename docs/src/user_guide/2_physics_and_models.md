# Physics and models
*Information about setting up a `Physics` object and boundary conditions to represent the flow physics*

## Physics model definition
---

A `Physics` object describes what is modelled in a region: the flow, the material, the turbulence
and energy models, sources and any other models, and the mesh (the `domain`). It holds parameters only; the
`Simulation` creates the fields when it binds the case, so a `Physics` can be built, inspected and reused freely.

```@docs; canonical=false
Physics
```

The kinds each keyword accepts are listed by `XCALibre.components()`, and `describe(T)` describes one of them
(its fields, defaults and keywords):

```@repl
using XCALibre
XCALibre.components().physics.flow
describe(KOmegaSST).defaults
```

The rest of this page gives the models available for each keyword:

* [Flows and materials](@ref)
* [Turbulence models](@ref)
* [Energy models](@ref)
* [Sources](@ref)

!!! warning

    The mesh given as `domain` must already be on the backend the case runs on, `adapt(backend, mesh)`. See
    [Backend selection](@ref).

## Flows and materials
---

The flow says which equations move the fluid; the material gives its properties. A solid (heat conduction only)
has a material and no flow, or a `PrescribedMotion`.

Flows:

- `Incompressible(; gravity=nothing)`: constant density; the pressure is kinematic (`p/ρ`). With an energy model it carries
  heat, and with `gravity` it is buoyant ([Heat and buoyancy](@ref)).
- `WeaklyCompressible(; gravity=nothing)`: density from the state equation at the reference pressure, for low-Mach flows with
  heat transfer.
- `Compressible(; gravity=nothing)`: density from the local pressure and temperature; with `energy = TotalEnergy()` and
  `algorithm = Godunov(...)` it covers supersonic flows with shocks.
- `VOF(; gravity)`: two immiscible phases with a sharp interface, captured by the volume fraction `alpha`; solves `p_rgh`
  with `VOFPISO(...)`.
- `DriftFlux(; diameter, gravity, Sc_t=0.7, alpha_min=1e-3)`: two phases with one velocity `U`, that of the mass of the mixture, and the slip of the dispersed
  phase (particles, drops or bubbles much smaller than a cell), which turbulence disperses with the Schmidt number `Sc_t`;
  solves `p_rgh` with `DriftFluxPISO(...)`. The slip follows drag, buoyancy, the acceleration of the flow and the response time of
  the grains. The volume flux `phif`, which has no divergence, differs from the flux of `U` by the slip. The material takes no `sigma`.
- `EFM(; sigma, beta, theta_m, gravity, ...)`: a thin liquid film on a surface, alone or under a gas ([Thin films](@ref)).
- `PrescribedMotion(RigidRotation(omega, axis; origin=(0, 0, 0)))`: a body moving with a given velocity, here
  `Ω × (x - origin)`. It solves nothing: it sets `U` and the volume flux `phif`, by which `Conduction()` convects `T`
  (`ρcₚ ∂T/∂t + ∇·(ρcₚ U T) = ∇·(κ∇T)`), so a spinning disc runs `HeatConduction()`. Give `T` a divergence scheme.

Materials:

- `Newtonian(; nu, rho=1.0)` or `Newtonian(; mu, rho=1.0)`: constant viscosity. With an energy equation it also takes `cp` and
  `kappa`, for buoyancy the thermal expansion coefficient `beta`, and as a phase of a two-phase flow `melting`
  ([Heat, melting and evaporation in two-phase flows](@ref)).
- `IdealGas(; cp, gamma or R, nu or mu, kappa=PrandtlNumber(Pr))`: `nu` or `mu` a number or a law of `T`
  (`Sutherland(; mu_ref, T_ref, S)`, `Polynomial`, ...). A law of `cp` makes a thermally perfect gas: give `R`, and
  `γ = cₚ/(cₚ - R)` follows per cell; the energy is `∫cₚ dT` from `Tref`, inverted by Newton for `T`.
- `TwoPhaseMixture(; tracked=:water, sigma=0.0, water=Newtonian(...), air=Newtonian(...))`: two named phases of `VOF` and
  `DriftFlux`, `alpha` the fraction of the `tracked` one (required), with the surface tension `sigma` of a `VOF` flow. The material blends
  `ρ = ρ₁α + ρ₂(1 - α)` and `ν = (μ₁α + μ₂(1 - α))/ρ` in cells and faces.
- `ConductingSolid(; rho, cp, kappa)`: each a number or a law of `T`; `kappa` may also be
  `Orthotropic(kx, ky, kz; axes)`, principal conductivities along `Cartesian(e1, e2)` axes fixed in space or
  `Cylindrical(axis, origin)` axes (radial, tangential, axial). `cryogenic_properties(:aluminium)` (`:steel`,
  `:copper`) gives the fitted `cp` and `kappa` laws of a metal between 4 and 300 K.

Material laws are functions of `T`, evaluated per cell in the precision of the fields:

- `Polynomial(:T, (a0, a1, ...))`: `a0 + a1 T + ...`, integrated in closed form.
- `LogPolynomial(:T, (a0, a1, ...))`: `10^(a0 + a1 log10 T + ...)`, the form of the cryogenic fits.
- `Tabulated(:T, Ts, values)`: linear between the points, constant beyond the ends.
- `Sutherland(; mu_ref, T_ref, S)`: the viscosity of a gas.

```julia
material = ConductingSolid(rho=2700.0, cp=Tabulated(:T, (100.0, 300.0, 600.0), (480.0, 900.0, 1040.0)),
    kappa=Orthotropic(40.0, 40.0, 2.0; axes=Cartesian((1, 0, 0), (0, 1, 0))))
material = IdealGas(cp=Polynomial(:T, (950.0, 0.2)), R=287.0, mu=Sutherland(mu_ref=1.8e-5, T_ref=288.15, S=110.4))
```

For example, an incompressible flow and a weakly compressible gas with Sutherland's law:

```julia
Physics(
    flow = Incompressible(), material = Newtonian(nu=1e-5),
    ...
)

Physics(
    flow = WeaklyCompressible(),
    material = IdealGas(cp=1005.0, gamma=1.4, mu=Sutherland(mu_ref=1.8e-5, T_ref=288.15, S=110.4)),
    energy = SensibleEnthalpy(Tref=288.15),
    ...
)
```

A law of the temperature needs an energy model that solves for it.

## Turbulence models
---

Turbulence models are given plainly, `turbulence = KOmegaSST()`; a flow without `turbulence` is laminar. The
models available:

```@repl
using XCALibre # hide
XCALibre.components().physics.turbulence
```

### RANS models

- `KOmega(; beta_plus=0.09, alpha1=0.52, beta1=0.072, sigma_k=0.5, sigma_omega=0.5)`: the Wilcox two-equation
  model; solves `k` and `omega` and gives the eddy viscosity `nut`. `KOmega(beta1=0.075)` changes one coefficient.
- `KOmegaSST(; ...)`: Menter's k-ω SST model.
- `KOmegaLKE(; Tu, ...)`: k-ω with the laminar kinetic energy `kl`, a transition model for the free-stream
  turbulence intensity `Tu`.

`k`, `omega`, `kl` and `nut` take boundary conditions like any other field.

#### Wall distance

`KOmegaSST` and `KOmegaLKE` use the distance to the nearest wall, `y`, computed when the run starts. The walls
are the patches where `U` has a `Wall` condition (or a wall function). The method is chosen with the
`wall_distance` keyword:
```julia
KOmegaSST()                                      # MeshWave() (default)
KOmegaSST(wall_distance=Poisson())               # Poisson distance
KOmegaLKE(Tu=0.01, wall_distance=Poisson(iterations=2000))
```
- `MeshWave()`: each cell carries the location of its nearest wall point and the straight-line distance to it. Cells touching a wall start from the exact closest point on the wall faces through their nodes; sweeps over the internal faces then let each cell take a neighbour's wall point whenever it is closer, until no cell changes. Exact on meshes aligned with the walls and at convex corners, and works unchanged on distributed meshes.
- `Poisson(; iterations=1000)`: y from the solution φ of ∇²φ = -1 with φ = 0 on the walls, y = -|∇φ| + √(|∇φ|² + 2φ). Exact for a single plane wall but inaccurate away from walls; it needs `y` entries in `solvers` and `schemes`.

For example, a steady, incompressible simulation using the `KOmega` model:
```julia
Physics(
    flow = Incompressible(), material = Newtonian(nu=1e-5),
    turbulence = KOmega(),
    ...
)
```

### LES models

LES models resolve unsteady eddies, so they need a transient run; an LES model with `time = Steady(...)` is an error. A transient case without `turbulence` resolves all scales (DNS, or quasi-DNS on general meshes).

- `Smagorinsky(; C=0.15)`: the classic sub-grid scale model. `nut` takes boundary conditions; zero gradient generally works well.
- `WALE(; C=0.325)`: the Wall-Adapting Local Eddy-viscosity model (Nicoud & Ducros, 1999); the eddy viscosity vanishes in pure shear and scales correctly near walls without damping functions.
- `KEquation(; ck=0.094, ce=1.048)`: a one-equation model that solves the sub-grid kinetic energy `k`.

With an LES model the faces keep no memory of their old flux, which would drain the large eddies; a DNS or an implicit LES asks for this with `flux_memory = NoFluxMemory()`: see [Memory of the face flux](4_runtime_and_solvers.md#Memory-of-the-face-flux).

For example, an incompressible LES simulation with the `Smagorinsky` model:
```julia
Physics(
    flow = Incompressible(), material = Newtonian(nu=1e-5),
    turbulence = Smagorinsky(),
    ...
)
```

## Energy models
---

```@repl
using XCALibre # hide
XCALibre.components().physics.energy
```

- `Isothermal()`: no energy equation (the default).
- `SensibleEnthalpy(; Tref, T_limits=nothing, Pr_t=0.85)`: solves the sensible enthalpy and gives the temperature
  `T`; for `WeaklyCompressible` and `Compressible` flows with the pressure-based algorithms. In an `Incompressible` flow it solves the
  temperature ([Heat and buoyancy](@ref)), in a two-phase flow that of the mixture ([Heat, melting and evaporation in two-phase flows](@ref)).
- `InternalEnergy(; Tref, T_limits=nothing, Pr_t=0.85)`: the same with the internal energy of a gas.
- `TotalEnergy(; Pr_t=0.85)`: the total energy of the density-based `Godunov` algorithm.
- `Conduction()`: heat conduction in a `ConductingSolid`, solving `T`.

A turbulent flow carries heat with the eddy diffusivity `ν_t/Pr_t`, `Pr_t` the turbulent Prandtl number. At a wall whose `nut` has a wall
function (`NutWallFunction`, `NutMixingLengthWallFunction`) the heat flux follows the thermal log law ``T^+ = Pr_t(u^+ + P)``, ``P`` the resistance of
the sublayer (Jayatilleke 1969), for every energy model and with `ConjugateHeat`, `ExternalWall` or a given temperature alike; nothing more is given.

Everything about the energy equation is given for the temperature `T`, whatever the model solves for: boundary conditions
(`Dirichlet(:wall, 310.0)`), initial values (`initial = (T = 300.0,)`), schemes, solver settings and its residuals in the log.

For example, a steady compressible RANS simulation with the `KOmegaLKE` model:
```julia
Physics(
    flow = WeaklyCompressible(),
    material = IdealGas(nu=1e-5, cp=1005.0, gamma=1.4, kappa=PrandtlNumber(0.7)),
    turbulence = KOmegaLKE(Tu=0.01),
    energy = SensibleEnthalpy(Tref=300.0),
    domain = mesh_dev
)
```

### Heat and buoyancy

An incompressible flow with an energy model solves ``\rho c_p(\partial_t T + \nabla\cdot(U T)) = \nabla\cdot(\kappa_{eff}\nabla T) + S``, in every algorithm of the flow. With `gravity`
the force on a unit mass is ``\beta(T_{ref} - T)\mathbf{g}`` (Boussinesq), and `p` is the pressure less its hydrostatic part at `Tref`:

```julia
Physics(
    flow = Incompressible(gravity=(0, -9.81, 0)),
    material = Newtonian(nu=1e-6, rho=1000.0, cp=4180.0, kappa=0.6, beta=2.1e-4),
    energy = SensibleEnthalpy(Tref=293.0),
    domain = mesh_dev
)
```

`WeaklyCompressible(gravity=...)` and `Compressible(gravity=...)` give a gas its whole weight `ρg`; `p` is then the static pressure, so an outlet of some height
takes a hydrostatic one. In both the weight is balanced with the pressure on the faces of the cells: a fluid at rest stays at rest on any mesh.

## Sources
---

`sources` gives, per solved field, a tuple of sources `S = Su + Sp·φ` (per unit volume), added to that field's
equation. `Sp ≤ 0` keeps the matrix diagonally dominant; a positive `Sp` is an error. A source is

- a formula of the fields by their names, [`@field`](@ref), explicit, or `LinearSource(Su, Sp)` with a part `Sp φ` solved with the field;
- a function of the cell centre and the time, `(x, t) -> Su`, explicit;
- a type of your own, a subtype of `AbstractSource` with its parameters and one function,
  `@maths source((; hv, T_inf)::Cooling) = (hv*T_inf, -hv)`, which gives `(Su, Sp)` or `Su` alone
  ([Implementing new sources](@ref)).

A source computed for all cells at once, such as the inference of a neural network, is a model that stores it in a field and gives it to the
equation ([Models that act on other equations](@ref)).

```julia
Physics(
    ...,
    sources = (
        T = ((x, t) -> 1e4*exp(-norm(x)^2/0.01),),   # a heat source W/m³ round the origin
        k = (MySink(:wake; rate=0.1),),             # in the cell group :wake only
        # a porous plug (Darcy and Forchheimer) in the cell group :plug, per unit mass (incompressible)
        U = LinearSource(0, @field(-(:nu/1e-8 + 0.5e4*norm(:U))); group=:plug),
    ),
)
```

A formula names any field of the region (`:rho`, `:nut`, `grad(:T)`) and the cell geometry (`:centre`, `:volume`). It is a term of the equation as that
is solved: per unit mass in the momentum of an `Incompressible` flow, per unit volume in every other. A number or a vector, `U = (0.1, 0, 0)`, is the same source in every cell.

```@docs; canonical=false
LinearSource
```

A source with a field `group` acts in that cell group only ([Cell groups](@ref)); by convention its constructor
takes the group's name first. Besides the solved fields, the key `continuity` gives a mass source of the continuity
equation (kg/(m³ s), or 1/s in incompressible flow), and `alpha` one of the volume fraction of a two-phase flow,
taken as `Su + Sp α` by its bounded transport; `interface_pressure` is a pressure (Pa) on the first phase of a `VOF` flow at its
surface, balanced with the surface tension. The density-based solver takes the sources of its conserved quantities,
`rhoU` and `rhoE`. Writing a new source is described in the contributor guide
([Implementing new sources](@ref)).

### Rotating zones

A rotating zone (multiple reference frame, MRF) is a cell group rotating at `omega` (rad/s) about `axis` through
`origin`, given as a source of `U`. The flow there is solved in the rotating frame with the absolute velocity: the
zone adds the Coriolis force `-ρ Ω × U`, makes the face fluxes of the zone relative to the frame and, with
`SensibleEnthalpy`, the work that conserves the rothalpy (the internal energy needs none). It works in `SIMPLE`, `PISO`, `CSIMPLE` and `CPISO`, and on a
distributed mesh in the algorithms that support one. Walls in the zone move with it (`RotatingWall` on `U`) or are
surfaces of revolution about the axis, as is the boundary of the group. `CylindricalVelocity(:U; axis, origin)`
writes the velocity in radial, tangential and axial components ([Post-processing](@ref)).

```julia
add_cellgroup!(mesh, :rotor, Circle([0, 0], 0.1)) # before adapting or distributing the mesh
Physics(
    flow = Incompressible(), material = Newtonian(nu=1e-5),
    sources = (U = (RotatingZone(:rotor; omega=100.0, axis=[0, 0, 1], origin=[0, 0, 0]),),),
    domain = mesh_dev
)
```

```@docs; canonical=false
RotatingZone
```

## Heat, melting and evaporation in two-phase flows
---

`energy = SensibleEnthalpy(Tref=...)` gives a `VOF` or `DriftFlux` flow an energy equation. Each phase then needs `cp` and
`kappa`, numbers or laws of `T`; with `VOF`, `mu` may be a law too. The equation is solved for the temperature, so the
schemes, solver, boundary conditions and sources go under `T`; it conserves the enthalpy the phases carry, latent heat
included, and a uniform temperature stays uniform while phases of unequal `cp` move. A few `outer_loops` couple it to the
flow. `T` takes no `Bounded` scheme.

A phase melts with `melting=Melting(T_solidus=..., T_liquidus=..., L=...)`. `f_l` is its liquid fraction and
`alpha_solid` the fraction of each cell its solid fills. The source `MushyZoneDarcy(C=...)` of `U` holds the solid still.
`Evaporation(phase; ...)`, given in the `models` of a `VOF` flow, takes mass and latent heat from the surface of a phase and pushes on it with
the recoil of the vapour; the gas expands, so the domain needs an opening.

```julia
steel = Newtonian(rho=7000.0, mu=6e-3, cp=Polynomial(:T, (500.0, 0.15)), kappa=30.0,
    melting=Melting(T_solidus=1650.0, T_liquidus=1700.0, L=2.7e5))
argon = Newtonian(rho=1.6, mu=2.2e-5, cp=520.0, kappa=0.018)
Physics(
    flow = VOF(gravity=(0.0, -9.81, 0.0)),
    material = TwoPhaseMixture(; tracked=:steel, sigma=1.8, steel, argon),
    energy = SensibleEnthalpy(Tref=300.0),
    sources = (U=MushyZoneDarcy(C=1e8),),
    models = (Evaporation(:steel; T_boiling=3100.0, L=6.1e6, molar_mass=0.056),),
    domain = mesh_dev
)
```

`examples/2D_laser_melting.jl` adds a laser traced ray by ray over the surface
(`examples/laser_ray_tracer.jl`), a model written as in the contributor guide.

```@docs; canonical=false
Melting
MushyZoneDarcy
Evaporation
```

## Learned models and training data
---

A trained network (Flux, Lux, ONNX: any callable on arrays on the device of the mesh) enters a case where its
output belongs: a boundary condition on a patch (a `prepare!` that calls it, as the inlet of the `Flux.jl` example
does), a model's `update!` (a learned eddy viscosity, or a source for the cells that the model gives to an equation) or
a material law. They share one list of features, by name:

- a field of the region (a vector or tensor gives a row per component: `Ux`, `Uy`, `Uz`), `grad(:U)`, its invariants
  `invariants(grad(:U))` (the rows `S:S` and `W:W` of the strain-rate and rotation tensors), `:wall_distance`,
  `:cell_volume`, or a formula with a label, `:speed => @field(norm(:U))`.
- A model takes them with `feature_matrix(names)`: a row for each and a column per owned cell, in the mesh float type on
  the device, of the present fields.
- A boundary condition declares `FeatureBuffer(patch, names)` in its `fields(bc, patch)`, a column per face of the patch
  with the values of its cell, and gathers it with `pack!` in `prepare!`. It takes fields of the region and `:cell_volume`.

The features are physical values: a network scales its own inputs (a first layer), so the same trained network works
in every case. Training data come from a run with the monitor `Sample`, given the same list of features:

```julia
features = (invariants(grad(:U)), :wall_distance)
monitors = (Sample(features; targets=(:nut,), every=Iterations(100)),)
```

Each due step writes `postProcessing/sample/<step>.csv`: a header of the labels and a line per cell, in the cell
order of the undecomposed mesh. Writing a learned model is described in the contributor guide
([A learned model](@ref)).

## Equations of your own
---

A model of a few lines solves equations XCALibre does not have, alone or beside a flow. It declares its fields and writes its equations in a function marked
[`@maths`](@ref), with terms such as `Time`, `Divergence`, `Laplacian`, `Si` and `ElasticStress` and with formulas of the fields:

```julia
import XCALibre.ModelFramework: fields, update!

struct DiffusionDecay{F} <: AbstractModel
    D::F
    λ::F
end
fields(::DiffusionDecay) = (phi=FieldSpec(ScalarField),)
@maths update!((; phi, D, λ)::DiffusionDecay) = solve!(Time(phi) - Laplacian(D, phi) + Si(λ, phi) == 0)
```

Boundary and initial values, schemes and solver of `phi` are given in the `Configuration` as for any field. `docs/templates/pde_template.jl` and `docs/templates/coupled_pde_template.jl` are
complete files to start from, and three examples solve known problems this way: `examples/2D_phase_separation.jl` (Cahn-Hilliard, two scalars with a mobility that
depends on the solution), `examples/2D_consolidation.jl` (a soil and its water, a displacement and a pressure) and, with the flow equations alone,
`examples/2D_pore_permeability.jl` (the permeability of a pore from one periodic cell). *Defining and solving equations* in the contributor guide has the rules.

## Units

Every input with a physical dimension may be given with units from [Unitful.jl](https://github.com/PainterQubits/Unitful.jl): material properties, flow, energy and source parameters, boundary and initial values, times and schedules, and monitor references. They are converted to SI when the `Simulation` is bound, so the solution is the same as with SI numbers; a bare number is read as SI. Boundary and initial values take the dimension of their field.

```julia
using Unitful
material = IdealGas(nu = 1.5e-5u"m^2/s", cp = 1005u"J/(kg*K)", gamma = 1.4)
energy = SensibleEnthalpy(Tref = 15u"°C")
boundaries = (U = [Dirichlet(:inlet, [10, 0, 0]u"m/s"), ...], T = [Dirichlet(:wall, 60u"°C"), ...])
time = Transient(dt=1u"ms", iterations=1000)
```

Temperatures in °C are converted to K; a case that gives some temperatures with units and others as bare numbers (read as K) is warned about. `Simulation(...; strict_units=true)` makes a bare number for an input with a dimension an error (zero is allowed, except for an absolute temperature).

## Domain definition
---

`domain` is the mesh, on the backend the case runs on:

```julia
Physics(
    flow = Incompressible(), material = Newtonian(nu=1e-5),
    domain = adapt(CUDABackend(), mesh) # for Nvidia GPUs
)
```

## Regions and interfaces
---

A simulation can hold several regions, each a `(Physics, Configuration)` pair with its own mesh, fields, schemes and solvers. `interfaces` join a patch of one region to a patch of another:

```julia
sim = Simulation(
    regions = (fluid = (fluid, fluid_numerics), solid = (solid, solid_numerics)),
    interfaces = (heated = Interface(:fluid => :wall, :solid => :outer; law=ConjugateHeat()),),
    time = Transient(dt=1e-3, iterations=1000)
)
```

- **Regions** are solved in the order given. They are all steady or all transient, share one clock, one time scheme and one float type, and take the smallest time step any of them allows.
- **The law** gives the condition of the fields it couples on both patches, so the `boundaries` of the regions leave those fields out there. `ConjugateHeat()` couples the temperature of solids (`Conduction()`) of flows (`SensibleEnthalpy`, `InternalEnergy`, `TotalEnergy`) and of films (`FilmEnergy`): both sides take one surface temperature and one heat flux, whatever the ratio of their conductivities. The axes of an `Orthotropic` conductivity must be aligned with the normal of the patch.
- **The two patches** have the same faces, in the same place. On a distributed run the regions are distributed separately and matching faces may be on different ranks.
- **The coupling** is implicit by default, `coupling=Monolithic()`: once the regions are solved in turn, their energy equations are solved together as one linear system, on any mix of solids and flows, so the interface takes no iterations and the heat that leaves one region enters the other in every step. `passes=n` repeats a step up to `n` times where the properties or the flow change strongly with the temperature. `rtol`, `itmax` and `memory` set the linear solve.
- **`coupling=Partitioned(passes=n)`** solves the regions in turn only, up to `n` times in each time step (or iteration of a steady run), and stops earlier once the imbalance of every interface is within its `rtol`; what is left of it is an error in the energy exchanged. The ports of components, regions under an explicit integrator, interfaces with `relax` below 1 and laws without an implicit form are always coupled this way. Follow the imbalance with `InterfaceBalance(:heated)` or `sim.log.heated.imbalance`.

A name that several regions share is given with its region: `sim[:solid => :T]`, `sim.log.solid.T`, `monitors = [:fluid => Forces(:wall)]`. Each region writes to a folder of its name. The VTK output has one `.vtm` file per time with all regions, and the OpenFOAM output has the layout of a multi-region case (`<time>/<region>/T`).

A condition of your own reads a field of the other region with [`other_side`](@ref)`(:T)` given as the value of one of its parameters, and a law of your own is an `AbstractInterfaceLaw`, checked with `XCALibre.Testing.test_interface`. See the example *Conjugate heat transfer: air over a heated plate*.

```@docs; canonical=false
Interface
ConjugateHeat
Monolithic
Partitioned
InterfaceBalance
other_side
```

## Thin films
---

`EFM` solves the thickness `h` and the depth-averaged velocity `U` of a liquid film. Its mesh is a 2D mesh, or the surface of a 3D one:

```julia
floor = surface_mesh(mesh, :floor)             # a cell on each face of the patch, flat or curved; several patches may be given
film = Physics(flow=EFM(sigma=0.07, beta=1, theta_m=75, gravity=(0, 0, -9.81)),
    material=Newtonian(nu=1e-6, rho=1000, cp=4180, kappa=0.6), energy=FilmEnergy(), turbulence=FilmTurbulence(), domain=floor)
```

The boundary patches of `floor` are named after the patches of `mesh` it meets, so the film leaves at `Extrapolated(:outlet)`. `split_patch(mesh, :floor, :drain, shape)` cuts a hole for a drain first.

- **Turbulence.** `Laminar()` takes a parabolic profile across the film. `FilmTurbulence()` changes to turbulent friction, profile and heat transfer above a Reynolds number `Uh/ν` of about 500.
- **Heat.** `FilmEnergy(; T_wall, q_wall)` solves the mean temperature `T` of the film, heated or cooled by its wall.
- **A moving wall.** `EFM(...; wall_motion=(u, v, w))`, or a `RigidRotation` for a rotating part.

A gas flows over the film when both are regions of one simulation:

```julia
sim = Simulation(
    regions = (gas = (gas, gas_numerics), film = (film, film_numerics), wall = (wall, wall_numerics)),
    interfaces = (
        surface = Interface(:gas => :floor, :film; law=FilmSurface()),                   # shear, pressure and heat
        base = Interface(:film => :underside, :wall => :top; law=ConjugateHeat())        # heat into a solid, optional
    ),
    time = Transient(dt=Adaptive(initial=1e-5, max_courant=0.5), end_time=1.0)
)
```

The gas is any `Incompressible`, `WeaklyCompressible` or `Compressible` flow, laminar, RANS or LES. It drives the film by the shear at the patch, wall functions included, and by its pressure, and it moves over the patch with the surface of the film. The interface gives the conditions of `U`, and of `T` when both regions have an energy model; the fields of the turbulence model keep their wall conditions on the patch. The mesh of the gas does not move with the film, which is taken as thin beside the cells of the gas.

```@docs; canonical=false
EFM
FilmTurbulence
FilmEnergy
FilmSurface
surface_mesh
split_patch
```

## Components with ports
---

A part of a system that is not meshed (an engine cycle, a pump, a battery pack) is a *component*: a small model of your own that reads averages at patches of the regions and gives them conditions. It is given in `components`, and an `Interface` joins each of its *ports* to a patch:

```julia
sim = Simulation(
    regions = (air = (air, numerics),),
    components = (core = EngineCore(),), # ports :inlet and :nozzle
    interfaces = (
        intake = Interface(:air => :compressor_face, :core => :inlet; law=FlowPort(), map=Averaged(weight=MassFlux())),
        exhaust = Interface(:core => :nozzle, :air => :nozzle; law=FlowPort(), map=Averaged())
    ),
    time = Steady(iterations=1000)
)
```

- **The law** says what crosses the port. `FlowPort()` joins a flow: the component reads `p`, `p0`, `T`, `T0`, the turbulence fields, the mass flow `mdot` and the flow of total enthalpy `H`, and sets a pressure (or with `control=:mass_flow` the mass flow) and the total temperature. `ConjugateHeat()` joins a wall: the component sets a temperature `T` and a conductance `h` and reads the heat flow `Q`. Neither patch takes a condition of its own for the fields the law couples.
- **The map** `Averaged(; weight)` averages over the patch, by area or by mass flux. What a component sets is a number, or a function of the position for a profile.
- **The order** of the interface is that of the flow: every flux is positive from its first side to its second. An outflow of the region is `:air => :face, :core => :inlet`, an inflow `:core => :nozzle, :air => :nozzle`.
- **The coupling.** The components are updated at the start of each coupling pass, then the regions are solved. A steady run is converged once the regions, the residuals of the components and the imbalance of every interface are. `Interface(...; relax=0.5)` damps a coupling that oscillates.

The named values of a component are read as fields are, `sim[:core => :mdot]`; they and its residuals are written to `postProcessing/core/values.csv`, and a restart takes them up. How to write a component is described in the contributor guide ([Components](@ref)); `examples/3D_nacelle_engine_core.jl` has a nacelle with a rotating fan around an engine core.

```@docs; canonical=false
Averaged
FlowPort
```

## Radiation and outer walls
---

`ExternalWall` is the condition of a wall that loses heat to surroundings the case does not solve, by convection and radiation. `SurfaceRadiation` is a component that exchanges radiation between surfaces of one region or several across a transparent gap. The heat it gives each face, `:q_rad`, is added by the condition of the surface: `ConjugateHeat(extra_flux=:q_rad)` where the surface is an interface, `ExternalWall(...; extra_flux=:q_rad)` elsewhere:

```julia
sim = Simulation(
    regions = (gas = (gas, gas_numerics), liner = (liner, liner_numerics)),
    components = (radiation = SurfaceRadiation(patches=(:gas => :hot_wall, :gas => :liner), emissivity=(0.9, 0.7), T_environment=300.0),),
    interfaces = (wall = Interface(:gas => :liner, :liner => :inner; law=ConjugateHeat(extra_flux=:q_rad)),),
    time = Steady(iterations=1000)
)
```

```@docs; canonical=false
SurfaceRadiation
ExternalWall
```

## Boundary conditions
---

Boundary conditions are given in `Configuration(boundaries=...)`: per field, one condition for every patch of the mesh. `Simulation` binds them to the mesh. XCALibre.jl offers a range of boundary conditions. They are specified by type and are classified under the `AbstractBoundary` type and subdivided into 4 additional abstract types `AbstractDirichlet`, `AbstractNeumann`, `AbstractPhysicalConstraint` and `AbstractWallFunction`. The complete abstract tree is illustrated below.

```@repl
using XCALibre # hide
using AbstractTrees # hide
# import Main.subtypes as subtypes # hide
    using InteractiveUtils # hide
AbstractTrees.children(d::DataType) = Main.subtypes(d) # hide
print_tree(AbstractBoundary) # hide
```

Philosophically, the four subtypes represent different physical types of boundary conditions:

- `AbstractDirichlet` boundary conditions are used to assign a concrete value to field at the boundary.
- `AbstractNeumann` boundaries are used to fix the field gradient at the boundary.
- `AbstractPhysicalConstraint` boundaries represent physical constraints imposed on the domain.
- `AbstractWallFunction` represent models for treating flow or turbulence quantities in wall regions.

### `AbstractDirichlet` conditions

```julia
Dirichlet(name, value)
```
- `name` is a symbol providing the boundary name
- `value` is a vector or scalar defining desired value at the boundary
  
```julia
Dirichlet(name, T)
```
- `name` is a symbol providing the boundary name
- `T` is the temperature at the boundary, given in the boundary list of `T`; the energy model converts it to what it solves for

```julia
DirichletFunction(name, func)
```

- `name` is a symbol providing the boundary name
- `func` is a function identifier. `func` is a user-defined function (but can also be a neural network) that returns a scalar or vector as a function of time and space.
- `func` must adhere to an internal contract. See [`XCALibre.Discretise.DirichletFunction`](@ref) for more details.

### `AbstractNeumann` conditions

```julia
Extrapolated(name)
```

- `name` is a symbol providing the boundary name

Assigns a zero-gradient condition semi-implicitly, using the cell-centre unknown
together with the cell-centre value from the previous iteration.

```julia
Zerogradient(name)
```

- `name` is a symbol providing the boundary name

Gives the face the value of the cell too, implicitly: the condition of an outlet
or a far field. `Extrapolated` and `Zerogradient` impose the same physical
condition through different numerical routes. At a wall or a plane of symmetry use
`Wall`, `Slip`, `Symmetry` or `Neumann(name, 0)`, which are more accurate where the
cells are not orthogonal to the boundary ([Discretisation schemes](@ref)).

```julia
FixedHeatFlux(name, value)
```

- `name` is a symbol providing the boundary name
- `value` is the wall heat flux in W/m^2, **positive into the domain**

Prescribes a wall heat flux on an energy field, for example

```julia
T = [
    FixedHeatFlux(:heatedWall, 40_000.0),
    Zerogradient(:outlet)
]
```

The condition replaces the whole diffusive face term with the known flux, so it
carries no dependence on the diffusion coefficient. That makes it valid for any
of the energy formulations without modification: the energy equation is
assembled as `- Laplacian(keff, he)` with `keff` scaled to whichever variable is
being solved (`k/cp` for `SensibleEnthalpy`, `k/cv` for `InternalEnergy`), so
the specific heat cancels and the prescribed value is the heat flux in W/m^2 in
every case. Setting `value = 0` gives an adiabatic wall.

Note that prescribing the flux is not the same as resolving the wall
temperature: on a wall-function mesh the near-wall thermal resistance is
modelled rather than resolved, so a wall temperature recovered from the first
cell inherits that treatment. Use `Dirichlet` instead when the wall
temperature is the quantity being imposed and the flux should follow.

```julia
NeumannFunction(name, func)
```

- `name` is a symbol providing the boundary name
- `func` is a function `func(coords, time, index)` (or an `XCALibreUserFunctor`) that gives the
  gradient along the outward face normal, `∇φ⋅n`: a number for a scalar field, or an `SVector`
  holding the normal derivative of each component for a vector field. It follows the same
  calling convention as `DirichletFunction`.

The face value is `φ_P + g δ`, with `δ` the distance from the cell centre to the face, and the
diffusive boundary flux is `Γ g A`. A constant scalar `g` reproduces `Neumann(name, g)`. For example, a heat flux varying along a wall
of a steady conduction case:

```julia
T = [
    NeumannFunction(:right, (x, t, i) -> -2.0*x[2]),
    Dirichlet(:left, 300.0)
]
```

See [`XCALibre.Discretise.NeumannFunction`](@ref) for the full contract.

### `Robin` condition

`Robin` imposes the mixed constraint `a·φ + b·∇φ·n = value` on a scalar field, e.g. a convective heat-transfer condition. `a=1, b=0` recovers `Dirichlet` and `a=0, b=1` recovers `Neumann`.

```@docs; canonical=false
Robin
```

### `InletOutlet` condition

`InletOutlet` is a zero gradient where the flow leaves the domain and a fixed value where it enters, for outlets with backflow and far fields with entrainment.

```@docs; canonical=false
InletOutlet
```

### Inlets from a reservoir, and of a mass flow

Where the pressure drives the flow, `TotalPressure` gives `p` the total pressure of the reservoir, `FlowDirection` the direction of `U` (normal to the patch by
default) and, in a gas, `TotalTemperature` its total temperature; speed, static pressure and temperature follow from the flow inside. `MassFlowInlet` sets
the velocity of a given mass flow, whatever the density becomes. They work in every flow algorithm.

```julia
boundaries = ( # a gas from a reservoir at 2 bar and 400 K
    p = [TotalPressure(:inlet, 2e5), Dirichlet(:outlet, 1.8e5), ...],
    U = [FlowDirection(:inlet), Zerogradient(:outlet), ...],
    T = [TotalTemperature(:inlet, 400.0), Zerogradient(:outlet), ...])
boundaries = ( # 0.2 kg/s
    U = [MassFlowInlet(:inlet, 0.2), Zerogradient(:outlet), ...],
    p = [Zerogradient(:inlet), Dirichlet(:outlet, 1e5), ...], ...)
```

```@docs; canonical=false
TotalPressure
TotalTemperature
FlowDirection
MassFlowInlet
```

### `AbstractPhysicalConstraint` conditions

`Wall` boundary conditions can be used to provide a boundary with a wall constraint. For the velocity it takes that of the wall, `Wall(name, [0.0, 0.0, 0.0])`; for a scalar such as the pressure, `Wall(name)`, the normal gradient is zero.
```julia
Wall(name, value)
```
- `name` is a symbol providing the boundary name
- `value` is a vector defining wall velocity e.g. [0, 0, 0]

```@docs; canonical=false
RotatingWall
```

`Symmetry` boundary condition can be used to assign a symmetry constraint to a given boundary patch in the domain. It can be used for both vector and scalar quantities.
```julia
Symmetry(name)
```
- `name` is a symbol providing the boundary name

`Slip` applies the same constraint as `Symmetry`: the patch is impermeable, so the face-normal component of a vector is removed, but both tangential components are retained and no tangential shear is exerted. Scalars receive an explicit zero-normal-gradient condition. Use it for symmetry planes, free-stream boundaries and inviscid walls. Use `Wall` instead when the patch should apply no-slip.
```julia
Slip(name)
```
- `name` is a symbol providing the boundary name

`Periodic` boundaries consist of a pair of boundary patches that behave as if they are physically connected. The faces of the two patches are matched when the simulation binds the case. One entry gives both patches, in the list of every field:

```julia
U = [Periodic(:top, :bottom), Dirichlet(:inlet, velocity), ...]
```

- `:top` and `:bottom` are the names of the two patches of the pair

With an axis the second patch is the first one turned about it: the two cuts of a sector of a machine or a pipe.

```julia
cuts = Periodic(:cut1, :cut2; axis=(0, 0, 1)) # through the origin, or `origin=(x, y, z)`
U = [cuts, Dirichlet(:inlet, velocity), ...]
```

The shift, or the angle, is taken from the patches. A turn may include a shift along the axis (a screw). Vectors and tensors turn with the flow through the pair; give inflow and wall conditions that repeat with the sector, such as `RotatingWall`. `examples/2D_taylor_couette_sector.jl` compares a sector with the exact flow.

The mesh holds the matched faces as connections, and every operator treats a pair as one interior face, with its skewness and non-orthogonal correction, on CPU, GPU and distributed meshes. Scalars, and the velocity of a translation, are implicit across the pair. Across a turn the velocity components couple: the block solve of an implicit `Godunov` and the Krylov method of `Coupled` take this in full, the momentum solve of the other algorithms takes part of it at the last iterate, which their iterations converge. Gravity (`VOF`, `DriftFlux`, `EFM`) may act along the shift of a pair, and along the axis of a turn.

Operators used outside a simulation need the connected mesh, `mesh = connect(mesh, [(:top, :bottom)])`; a distributed one is connected by `distribute(...; periodic_patches=[(:top, :bottom)])`. Both take `Periodic(...; axis)` in place of the names.

### `AbstractWallFunction` conditions

`KWallFunction` provides a turbulent kinetic energy boundary condition for high-Reynolds models.
```julia
KWallFunction(name)
```
- `name` is a symbol providing the boundary name

`OmegaWallFunction` provides a value for the specific dissipation rate for both low- and high-Reynolds model.
```julia
OmegaWallFunction(name)
```
- `name` is a symbol providing the boundary name

`NutWallFunction` provides a value for the eddy viscosity for high-Reynolds models
```julia
NutWallFunction(name)
```
- `name` is a symbol providing the boundary name

With an energy model the wall also takes the thermal log law ([Energy models](@ref)).

### Assigning conditions

Every patch of the mesh needs a condition for every field the case solves. For example, a laminar incompressible
case solves `U` and `p`:

```@example case1
using XCALibre

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
grid = "backwardFacingStep_10mm.unv"
mesh_file = joinpath(grids_dir, grid)
mesh = UNV2D_mesh(mesh_file, scale=0.001)

backend = CPU() #  run on CPU
mesh_dev = mesh # dummy assignment 

# Flow conditions
velocity = [1.5, 0.0, 0.0]
nu = 1e-3
Re = velocity[1]*0.1/nu # Reynolds number

# Physics models
model = Physics(
    flow = Incompressible(), material = Newtonian(nu = nu),
    domain = mesh_dev
    )

# Define boundary conditions
BCs = (
        U = [
            Dirichlet(:inlet, velocity),
            Extrapolated(:outlet),
            Wall(:wall, [0.0, 0.0, 0.0]),
            Wall(:top, [0.0, 0.0, 0.0])
        ], 
        p = [
            Extrapolated(:inlet),
            Dirichlet(:outlet, 0.0),
            Wall(:wall), # scalar wall - set up as zero gradient
            Wall(:top)   # scalar wall - set up as zero gradient
        ]
    )
HTML("") # hide
```
!!! hint

    `describe(sim)` lists the fields of a bound case and their conditions; a missing or unknown patch is an error
    that names it when the `Simulation` is built.
