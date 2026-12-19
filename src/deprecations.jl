# NEW SECTION: 0.7 forms
# Each 0.7 user form removed in 0.8 raises an error naming its replacement (docs/src/migration_0.8.md).

export Fluid, Solid, Momentum, Viscosity, Phase, Gravity, RANS, LES, Energy, Enthalpy, IEnergy
export simple!, piso!, cpiso!, csimple!, laplace!, godunov!
export assign, construct_periodic, setField_Box!, setField_Circle2D!, setField_Sphere3D!, setField_Expression!
export boundary_average, stress_tensor, potential_flow!, limit_gradient!, interpolate_upwind!, interpolate_vanleer!

struct Removed08 <: Exception
    old::String
    new::String
end
Base.showerror(io::IO, e::Removed08) =
    print(io, e.old, " was removed in XCALibre 0.8: ", e.new, ". See docs/src/migration_0.8.md")

# the 0.7 forms: old spelling => what replaces it
const REMOVED_08 = (
    Fluid = "Fluid{...}(...)" => "give `flow = Incompressible()` (or WeaklyCompressible(), Compressible(), VOF(...), DriftFlux(...)) and `material = Newtonian(...)` (or IdealGas(...), TwoPhaseMixture(...)) to Physics",
    Solid = "Solid{...}(...)" => "give `material = ConductingSolid(rho=..., cp=..., kappa=...)` to Physics",
    Momentum = "Momentum{EFM}(...)" => "give `flow = EFM(sigma=..., beta=..., theta_m=..., gravity=...)` to Physics",
    Viscosity = "Viscosity{...}(...)" => "give the viscosity to the material: `IdealGas(nu=...)` or `IdealGas(mu=Sutherland(...))`",
    Phase = "Phase(...)" => "give `material = TwoPhaseMixture(sigma=..., phase1=Newtonian(...), phase2=Newtonian(...))`",
    Gravity = "Gravity(g)" => "give the gravity vector to the flow: `VOF(gravity=g)`, `DriftFlux(gravity=g)`",
    RANS = "RANS{Model}(...)" => "give the model plainly, `turbulence = KOmegaSST()`; omit `turbulence` for laminar flow",
    LES = "LES{Model}(...)" => "give the model plainly, `turbulence = Smagorinsky()`",
    Energy = "Energy{Model}(...)" => "give the model plainly, `energy = SensibleEnthalpy(Tref=...)`; omit `energy` for isothermal flow",
    Enthalpy = "Enthalpy(cp, Tref)" => "give `FixedTemperature(:patch, T)`: cp comes from the material, Tref from the energy model",
    IEnergy = "IEnergy(cv, Tref)" => "give `FixedTemperature(:patch, T)`: cv comes from the material, Tref from the energy model",
    var"simple!" = "simple!(model, config)" => "run!(Simulation(model, config; runtime)) with `algorithm = SIMPLE()` in Configuration",
    var"piso!" = "piso!(model, config)" => "run!(Simulation(model, config; runtime)) with `algorithm = PISO()` in Configuration",
    var"cpiso!" = "cpiso!(model, config)" => "run!(Simulation(model, config; runtime)) with `algorithm = CPISO()` in Configuration",
    var"csimple!" = "csimple!(model, config)" => "run!(Simulation(model, config; runtime)) with `algorithm = CSIMPLE()` in Configuration",
    var"laplace!" = "laplace!(model, config)" => "run!(Simulation(model, config; runtime)) of a Conduction() case",
    var"godunov!" = "godunov!(model, config)" => "run!(Simulation(model, config; runtime)) with `algorithm = Godunov(...)` in Configuration",
    assign = "assign(region=mesh, bcs)" => "give the boundary conditions unbound, `boundaries = (U = [...], p = [...])`: Simulation binds them",
    construct_periodic = "construct_periodic(mesh, backend, :a, :b)" => "give `Periodic(:a, :b)` in the boundary list of each field",
    var"setField_Box!" = "setField_Box!(...)" => "give `initial = (alpha = Box(lo, hi; inside=v),)` in Configuration",
    var"setField_Circle2D!" = "setField_Circle2D!(...)" => "give `initial = (alpha = Sphere(centre, radius; inside=v),)` in Configuration",
    var"setField_Sphere3D!" = "setField_Sphere3D!(...)" => "give `initial = (alpha = Sphere(centre, radius; inside=v),)` in Configuration",
    var"setField_Expression!" = "setField_Expression!(...)" => "give `initial = (φ = x -> ...,)`, a function of the cell centre, in Configuration",
    boundary_average = "boundary_average(patch, φ, bcs, config)" => "surface_average(sim, :φ, :patch)",
    stress_tensor = "stress_tensor(U, ν, νt, config)" => "form -ν_eff (∇U + ∇Uᵀ) from a gradient of sim[:U]",
    var"potential_flow!" = "potential_flow!(model, config)" => "give `initial = (U = PotentialFlow(),)` in Configuration",
    var"limit_gradient!" = "limit_gradient!(limiter, ∇φ, φ, config)" => "Grad(φ; mesh, scheme, limiter, bcs) and grad!(∇φ), which limits",
    var"interpolate_upwind!" = "interpolate_upwind!(φf, φ, mdotf, config)" => "interpolate!(mesh, φf, φ, Upwind(), mdotf, ())",
    var"interpolate_vanleer!" = "interpolate_vanleer!(φf, φ, ∇φ, mdotf, config)" => "interpolate!(mesh, φf, φ, TVD(VanLeer()), mdotf, (); grad=∇φ)",
)

removed(name::Symbol) = throw(Removed08(REMOVED_08[name]...))

for name ∈ (:Fluid, :Solid, :Momentum, :Viscosity, :RANS, :LES, :Energy)
    @eval struct $name{T}
        $name{T}(args...; kwargs...) where T = removed($(QuoteNode(name)))
    end
end
for name ∈ (:Phase, :Gravity, :Enthalpy, :IEnergy)
    @eval struct $name
        $name(args...; kwargs...) = removed($(QuoteNode(name)))
    end
end
for name ∈ (Symbol("simple!"), Symbol("piso!"), Symbol("cpiso!"), Symbol("csimple!"), Symbol("laplace!"), Symbol("godunov!"),
        :assign, :construct_periodic, Symbol("setField_Box!"), Symbol("setField_Circle2D!"), Symbol("setField_Sphere3D!"),
        Symbol("setField_Expression!"), :boundary_average, :stress_tensor, Symbol("potential_flow!"), Symbol("limit_gradient!"),
        Symbol("interpolate_upwind!"), Symbol("interpolate_vanleer!"))
    @eval $name(args...; kwargs...) = removed($(QuoteNode(name)))
end

# 0.7 forms of names 0.8 keeps
Driver.run!(::Physics, ::Configuration; kwargs...) = throw(Removed08("run!(model, config)",
    "sim = run!(Simulation(model, config; runtime, output, ...)), the fields in sim[:U], the residuals in sim.log"))
