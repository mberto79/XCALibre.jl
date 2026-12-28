# NEW SECTION: 0.7 forms
# Each 0.7 user form removed in 0.8 raises an error naming its replacement (docs/src/migration_0.8.md).

using .ModelFramework: Removed08

# the 0.7 forms: old spelling => what replaces it
const _TIME_08 = "give `Simulation(model, config; time)` with `Steady(iterations=n, stop_when=Converged(1e-7))` or `Transient(scheme; dt, end_time)`; `stop_at` and `report` are keywords of `Simulation`"
const REMOVED_08 = (
    Runtime = "Runtime(...)" => _TIME_08,
    FixedTemperature = "FixedTemperature(:patch, T)" => "give the conditions of the temperature, `T = [Dirichlet(:patch, T), ...]`, with every energy model",
    AdaptiveTimeStepping = "AdaptiveTimeStepping(...)" => "give `Transient(scheme; dt=Adaptive(initial=dt, max_courant=0.75), end_time)`",
    Fluid = "Fluid{...}(...)" => "give `flow = Incompressible()` (or WeaklyCompressible(), Compressible(), VOF(...), DriftFlux(...)) and `material = Newtonian(...)` (or IdealGas(...), TwoPhaseMixture(...)) to Physics",
    Solid = "Solid{...}(...)" => "give `material = ConductingSolid(rho=..., cp=..., kappa=...)` to Physics",
    Momentum = "Momentum{EFM}(...)" => "give `flow = EFM(sigma=..., beta=..., theta_m=..., gravity=...)` to Physics",
    Viscosity = "Viscosity{...}(...)" => "give the viscosity to the material: `IdealGas(nu=..., ...)` or `IdealGas(mu=Sutherland(...), ...)`",
    SupersonicFlow = "Fluid{SupersonicFlow}" => "give `flow = Compressible()`, `energy = TotalEnergy()` and `algorithm = Godunov(...)`",
    Incompressible_MRF = "Fluid{Incompressible_MRF}" => "give `flow = Incompressible()`, `add_cellgroup!(mesh, :zone, Cylinder(p1, p2, radius))` and `sources = (U = (RotatingZone(:zone; omega, axis, origin),),)`",
    Multiphase = "Fluid{Multiphase}" => "give `flow = VOF(gravity=g)` and `material = TwoPhaseMixture(...; tracked)`",
    SutherlandViscosity = "Viscosity{SutherlandViscosity}" => "give `IdealGas(mu = Sutherland(mu_ref=..., T_ref=..., S=...), ...)`",
    ConstantViscosity = "Viscosity{ConstantViscosity}" => "give `IdealGas(nu = ν, ...)`",
    RotatingFrames2D = "RotatingFrames2D(; hardware, mesh, frames)" => "give `add_cellgroup!(mesh, :zone, Cylinder(p1, p2, radius))` and `sources = (U = (RotatingZone(:zone; omega, axis, origin),),)`",
    RotatingFrames3D = "RotatingFrames3D(; hardware, mesh, frames)" => "give `add_cellgroup!(mesh, :zone, Cylinder(p1, p2, radius))` and `sources = (U = (RotatingZone(:zone; omega, axis, origin),),)`",
    RotatingFrame = "RotatingFrame(; omega, ...)" => "give `add_cellgroup!(mesh, :zone, Cylinder(p1, p2, radius))` and `sources = (U = (RotatingZone(:zone; omega, axis, origin),),)`",
    SIMPLE_MRF = "SIMPLE_MRF()" => "give `algorithm = SIMPLE()` or none: a RotatingZone source works in SIMPLE, PISO, CSIMPLE and CPISO",
    Phase = "Phase(...)" => "give `material = TwoPhaseMixture(water=Newtonian(...), air=Newtonian(...); tracked=:water, sigma=...)`",
    Gravity = "Gravity(g)" => "give the gravity vector to the flow: `VOF(gravity=g)`, `DriftFlux(gravity=g)`",
    RANS = "RANS{Model}(...)" => "give the model plainly, `turbulence = KOmegaSST()`; omit `turbulence` for laminar flow",
    LES = "LES{Model}(...)" => "give the model plainly, `turbulence = Smagorinsky()`",
    Energy = "Energy{Model}(...)" => "give the model plainly, `energy = SensibleEnthalpy(Tref=...)`; omit `energy` for isothermal flow",
    Enthalpy = "Enthalpy(cp, Tref)" => "give `T = [Dirichlet(:patch, T), ...]`: cp comes from the material, Tref from the energy model",
    IEnergy = "IEnergy(cv, Tref)" => "give `T = [Dirichlet(:patch, T), ...]`: cv comes from the material, Tref from the energy model",
    var"simple!" = "simple!(model, config)" => "run!(Simulation(model, config; time)) with `algorithm = SIMPLE()` in Configuration",
    var"piso!" = "piso!(model, config)" => "run!(Simulation(model, config; time)) with `algorithm = PISO()` in Configuration",
    var"cpiso!" = "cpiso!(model, config)" => "run!(Simulation(model, config; time)) with `algorithm = CPISO()` in Configuration",
    var"csimple!" = "csimple!(model, config)" => "run!(Simulation(model, config; time)) with `algorithm = CSIMPLE()` in Configuration",
    var"laplace!" = "laplace!(model, config)" => "run!(Simulation(model, config; time)) of a Conduction() case",
    var"godunov!" = "godunov!(model, config)" => "run!(Simulation(model, config; time)) with `algorithm = Godunov(...)` in Configuration",
    assign = "assign(region=mesh, bcs)" => "give the boundary conditions unbound, `boundaries = (U = [...], p = [...])`: Simulation binds them",
    construct_periodic = "construct_periodic(mesh, backend, :a, :b)" => "give `Periodic(:a, :b)` in the boundary list of each field",
    periodic_pair = "periodic_pair(Periodic(:a, :b), mesh)" => "connect the mesh, `connect(mesh, [(:a, :b)])`; its operators read `mesh.connections`",
    PeriodicParent = "PeriodicParent(...)" => "give `Periodic(:a, :b)` in the boundary list of each field",
    var"setField_Box!" = "setField_Box!(...)" => "give `initial = (alpha = Box(lo, hi; inside=v),)` in Configuration",
    var"setField_Circle2D!" = "setField_Circle2D!(...)" => "give `initial = (alpha = Sphere(centre, radius; inside=v),)` in Configuration",
    var"setField_Sphere3D!" = "setField_Sphere3D!(...)" => "give `initial = (alpha = Sphere(centre, radius; inside=v),)` in Configuration",
    var"setField_Expression!" = "setField_Expression!(...)" => "give `initial = (φ = x -> ...,)`, a function of the cell centre, in Configuration",
    LimitedLinearUpwind = "LimitedLinearUpwind()" => "give `Limited(LinearUpwind())`",
    BoundedUpwind = "BoundedUpwind()" => "give `Bounded(Upwind())`",
    var"multiphase!" = "multiphase!(model, config)" => "run!(Simulation(model, config; time)) with `algorithm = VOFPISO()` or `DriftFluxPISO()` in Configuration",
    var"filmModel!" = "filmModel!(model, config)" => "run!(Simulation(model, config; time)) with `algorithm = FilmPISO()` in Configuration",
    boundary_average = "boundary_average(patch, φ, bcs, config)" => "surface_average(sim, :φ, :patch)",
    pressure_force = "pressure_force(patch, p, rho)" => "forces(sim, :patch).pressure, or the Forces(:patch) monitor",
    viscous_force = "viscous_force(patch, U, rho, ν, νt, U_bcs)" => "forces(sim, :patch).viscous, or the Forces(:patch) monitor",
    stress_tensor = "stress_tensor(U, ν, νt, config)" => "form -ν_eff (∇U + ∇Uᵀ) from a gradient of sim[:U]",
    var"potential_flow!" = "potential_flow!(model, config)" => "give `initial = (U = PotentialFlow(),)` in Configuration",
    var"limit_gradient!" = "limit_gradient!(limiter, ∇φ, φ, config)" => "Grad(φ; mesh, scheme, limiter, bcs) and grad!(∇φ), which limits",
    var"interpolate_upwind!" = "interpolate_upwind!(φf, φ, mdotf, config)" => "φf = FaceView(φ, Upwind(); mesh, flux=mdotf); interpolate!(φf)",
    StrainRate = "StrainRate(∇U, ∇Uᵀ, U)" => "symm(∇U[i]) where it is read; bind ∇U with `grad(U)`",
    Vorticity = "Vorticity(U, ∇U)" => "skew(∇U[i]) where it is read",
    Dev = "Dev(S)" => "dev(S[i]) where it is read",
    Dev2 = "Dev2(S)" => "dev2(S[i]) where it is read",
    Sqr = "Sqr(U)" => "U[i]*U[i]' where it is read",
    MagSqr = "MagSqr(U)" => "magsqr(U[i]) where it is read",
    activate_multithread = "activate_multithread(backend)" => "give `backend = CPU(static=true)` to Simulation for NUMA first touch; Julia's threads (`-t`) are used, and MPI ranks take one BLAS thread each",
    var"interpolate_vanleer!" = "interpolate_vanleer!(φf, φ, ∇φ, mdotf, config)" => "φf = FaceView(φ, TVD(VanLeer()); mesh, flux=mdotf, grad=∇φ); interpolate!(φf)",
)

removed(name::Symbol) = throw(Removed08(REMOVED_08[name]...))

const _TYPES_08 = (:Fluid, :Solid, :Momentum, :Viscosity, :RANS, :LES, :Energy)
const _TAGS_08 = (:Phase, :Gravity, :Enthalpy, :IEnergy, :SupersonicFlow, :Incompressible_MRF, :Multiphase,
    :SutherlandViscosity, :ConstantViscosity)
for name ∈ keys(REMOVED_08)
    q = QuoteNode(name)
    if name ∈ _TYPES_08
        @eval struct $name{T}
            $name{T}(args...; kwargs...) where T = removed($q)
        end
    elseif name ∈ _TAGS_08
        @eval struct $name
            $name(args...; kwargs...) = removed($q)
        end
    else
        @eval $name(args...; kwargs...) = removed($q)
    end
    @eval export $name
end

# 0.7 forms of names 0.8 keeps
const _PROBE_08 = Removed08("Probe(U, mesh; location=x, name=n)", "give `Probe(:U, (x, y, z); name=n)` in `monitors`")
Postprocess.Probe(field, ::Mesh.AbstractMesh; kwargs...) = throw(_PROBE_08)
Postprocess.Probe(field; location, kwargs...) = throw(_PROBE_08)
Driver.run!(::Physics, ::Configuration; kwargs...) = throw(Removed08("run!(model, config)",
    "sim = run!(Simulation(model, config; time, output, ...)), the fields in sim[:U], the residuals in sim.log"))
