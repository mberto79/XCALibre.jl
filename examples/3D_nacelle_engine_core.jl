# A nacelle and its fan with an engine core that is not meshed: a component takes the flow at the compressor face and
# gives it back, hotter and at the same mass flow plus the fuel, at the nozzle
using XCALibre
# using CUDA # Run this if using NVIDIA GPU
import XCALibre.ModelFramework: ports, fields, update!, residuals, set!
include("nacelle_mesh.jl")

backend = CPU() # CUDABackend()
domain = adapt(backend, nacelle_mesh())

# NEW SECTION: the engine core

# a compressor of a given corrected flow `ṁ √(T0/T_ref)/(p0/p_ref)` and the fuel that heats the gas to T04, of which the
# turbine leaves T05 at the nozzle
@kwdef struct EngineCore{T} <: AbstractComponent
    corrected_flow::T = 60.0 # kg/s
    T05::T = 800.0           # K
    cp::T = 1005.0
    heating_value::T = 43e6  # J/kg
end
ports(::EngineCore) = (:inlet, :nozzle)
fields(::EngineCore) = (mdot=ScalarSpec(), mdot_fuel=ScalarSpec(), change=ScalarSpec())

function update!(core::Bound{<:EngineCore})
    (; corrected_flow, T05, cp, heating_value) = core.params
    (; inlet, nozzle) = core
    mdot = corrected_flow*(inlet.p0/101325)/sqrt(inlet.T0/288.15)
    fuel = mdot*cp*(T05 - inlet.T0)/heating_value
    set!(core.change, abs(mdot - core.mdot[])/mdot)
    set!(core.mdot, mdot)
    set!(core.mdot_fuel, fuel)
    set!(inlet; mdot)
    set!(nozzle; mdot=mdot + fuel, T0=T05, k=10.0, omega=2000.0)
end
residuals(core::Bound{<:EngineCore}) = (; mdot=core.change[])

# NEW SECTION: the flow

omega_fan = 200.0 # rad/s
U∞, T∞, p∞, k∞, ω∞ = [80.0, 0.0, 0.0], 288.15, 101325.0, 2.0, 1000.0

model = Physics(;
    time = Steady(),
    flow = WeaklyCompressible(),
    material = IdealGas(nu=1.5e-5, cp=1005.0, gamma=1.4, kappa=PrandtlNumber(0.7)),
    turbulence = KOmega(),
    energy = SensibleEnthalpy(Tref=288.15),
    sources = (U=(RotatingZone(:fan; omega=omega_fan, axis=[1, 0, 0], origin=[0, 0, 0]),),),
    domain
)

# the patches that are not ports: `inlet` and `outlet` of the domain, then slip and no-slip surfaces
conditions(inlet, outlet, wall) = [inlet, outlet, Slip(:farfield), Slip(:hub), wall.((:nacelle, :blades, :casing))...]
blades = RotatingWall(:blades; omega=omega_fan, centre=[0.0, 0.0, 0.0], axis=[1.0, 0.0, 0.0])
boundaries = (
    U = conditions(Dirichlet(:inlet, U∞), Zerogradient(:outlet), w -> w === :blades ? blades : Wall(w, [0.0, 0.0, 0.0])),
    p = conditions(Zerogradient(:inlet), Dirichlet(:outlet, p∞), Wall),
    he = conditions(FixedTemperature(:inlet, T∞), Zerogradient(:outlet), Zerogradient),
    k = conditions(Dirichlet(:inlet, k∞), Zerogradient(:outlet), KWallFunction),
    omega = conditions(Dirichlet(:inlet, ω∞), Zerogradient(:outlet), OmegaWallFunction),
    nut = conditions(Dirichlet(:inlet, k∞/ω∞), Zerogradient(:outlet), NutWallFunction)
)

upwind = Schemes(divergence=Upwind())
setup(relax) = SolverSetup(; solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-5, relax, rtol=1e-2)
numerics = Configuration(;
    algorithm = CSIMPLEC(),
    schemes = (rho=Schemes(), U=upwind, p=Schemes(), he=upwind, k=upwind, omega=upwind),
    solvers = (U=setup(0.7), p=setup(0.5), he=setup(0.7), k=setup(0.6), omega=setup(0.6)),
    boundaries,
    initial = (U=U∞, p=p∞, T=T∞, rho=p∞/(287*T∞), k=k∞, omega=ω∞, nut=k∞/ω∞)
)

# NEW SECTION: the two together

sim = Simulation(
    regions = (air = (model, numerics),),
    components = (core = EngineCore(),),
    interfaces = (
        intake = Interface(:air => :compressor_face, :core => :inlet; law=FlowPort(control=:mass_flow), map=Averaged(weight=MassFlux()), relax=0.5),
        exhaust = Interface(:core => :nozzle, :air => :nozzle; law=FlowPort(control=:mass_flow), map=Averaged(), relax=0.5)
    ),
    runtime = Runtime(iterations=1000),
    output = Output(every=Iterations(500)),
    monitors = [InterfaceBalance(:intake), InterfaceBalance(:exhaust)],
    overwrite = true
)
run!(sim)

sim[:core => :mdot][], sim[:core => :mdot_fuel][] # also in postProcessing/core/values.csv
