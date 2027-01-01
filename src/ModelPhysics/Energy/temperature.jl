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
    Tf=face_values(FaceScalarField, :T; units=SI.temperature), kappaf=work_field(FaceScalarField; units=SI.conductivity))
slot(::ConvectedHeat) = AfterCorrection()

@maths function update!((; T, rho, cp, phif, kappaf, T_limits, self)::ConvectedHeat)
    linearise!(self)
    solve!(Time(rho*cp, T) + Divergence(rho*cp*phif, T) - Laplacian(kappaf, T) == 0; bounds=something(T_limits, ()))
end
@maths linearise!((; kappaf, kappa, rho, cp, nu, nut, Pr_t)::ConvectedHeat) =
    kappaf .= kappa + rho*cp*eddy_diffusivity(nut, rho*nu*cp/kappa; Pr_t)
