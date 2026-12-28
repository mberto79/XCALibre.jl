# what turns the diffusive flux of the energy equation into W: 1 unless the equation is that of T alone
heat_scale(models) = heat_scale(ModelFramework.params(models.energy), ModelFramework.params(models.material))
heat_scale(energy, material) = 1

# the energy of a fluid of constant density, which `SensibleEnthalpy` becomes there: ρcₚ(∂T/∂t + ∇⋅(U T)) = ∇⋅(κ_eff ∇T) + S
struct ConvectedHeat{T,L,P} <: AbstractEnergyModel
    Tref::T
    T_limits::L
    Pr_t::P
end
units(::Type{<:ConvectedHeat}) = units(SensibleEnthalpy)
_energy(e::SensibleEnthalpy, ::Incompressible, material::Newtonian) = ConvectedHeat(e.Tref, e.T_limits, e.Pr_t)

fields(::ConvectedHeat) = (T=FieldSpec(ScalarField; units=SI.temperature, predicted=false),
    Tf=work_field(FaceScalarField; units=SI.temperature), kappaf=work_field(FaceScalarField; units=SI.conductivity))
dependencies(::Type{<:ConvectedHeat}) = (:phif, :nu, :nutf)
slot(::ConvectedHeat) = AfterCorrection()

function setup(m::ConvectedHeat, state)
    (; T, Tf, kappaf, phif, nu, nutf, region) = state
    F = value_type(mesh(region))
    material = ModelFramework.params(region.models.material)
    κ, ρcp = map(ConstantScalar ∘ F, (material.kappa, material.rho*material.cp))
    alphat = eddy_diffusivity(region, nutf, ConstantScalar(nu[1]*ρcp[1]/κ[1]), m.Pr_t; buffer=kappaf)
    T_eqn = Equation(Time(ρcp, T) + Divergence(@field(ρcp*phif), T) - Laplacian(kappaf, T) == 0;
        region, bounds=something(m.T_limits, ()))
    (; T_eqn, κ, ρcp, alphat, Tface=bind!(region, face(T; buffer=Tf)))
end

diffusivity!(m::Bound{<:ConvectedHeat}) = (eddy_diffusivity!(m.alphat); @. m.kappaf = m.κ + m.ρcp*m.alphat.result)
linearise!(m::Bound{<:ConvectedHeat}) = diffusivity!(m)
start!(m::Bound{<:ConvectedHeat}) = derived!(m)
derived!(m::Bound{<:ConvectedHeat}) = interpolate!(m.Tface)
update!(m::Bound{<:ConvectedHeat}) = (diffusivity!(m); solve!(m.T_eqn); derived!(m))
