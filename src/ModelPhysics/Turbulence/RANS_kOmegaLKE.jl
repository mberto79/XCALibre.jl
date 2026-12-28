export KOmegaLKE

# Medina, H., Beechook, A., Saul, J., Porter, S., Aleksandrova, S. and Benjamin, S., Open source computational fluid
# dynamics using OpenFOAM, Royal Aeronautical Society, General Aviation Conference, 2015 (and Medina et al. 2018)

"""
    KOmegaLKE(; Tu, wall_distance=MeshWave(), C1=0.02974, C2=59.79, C3=1.191, C4=1.65e-13, Cmu=0.09,
        Comega1=0.52, Comega2=0.0708, Ccrit=76500, CSS=1.45, Cv=0.43, sigma_k=0.5, sigma_d=0.125, sigma_kl=0.0125,
        sigma_omega=0.5)

k-ω laminar kinetic energy transition model for the free-stream turbulence intensity `Tu`. Owns `k`, `omega`, `kl`
(solved), `nut`, `nutf` and the wall distance `y` to the wall patches of `U`.
"""
@kwdef struct KOmegaLKE{T,D} <: AbstractRANSModel
    Tu::T
    wall_distance::D = MeshWave()
    C1::T = 0.02974
    C2::T = 59.79
    C3::T = 1.191
    C4::T = 1.65e-13
    Cmu::T = 0.09
    Comega1::T = 0.52
    Comega2::T = 0.0708
    Ccrit::T = 76500.0
    CSS::T = 1.45
    Cv::T = 0.43
    sigma_k::T = 0.5
    sigma_d::T = 0.125
    sigma_kl::T = 0.0125
    sigma_omega::T = 0.5
end

fields(::KOmegaLKE) = (
    k = FieldSpec(ScalarField; units=SI.specific_energy, bounds=NeighbourAverage()),
    omega = FieldSpec(ScalarField; units=SI.frequency, bounds=NeighbourAverage()),
    kl = FieldSpec(ScalarField; units=SI.specific_energy, bounds=NeighbourAverage()),
    nut = FieldSpec(ScalarField; units=SI.kinematic_viscosity, solved=false),
    kf = work_field(FaceScalarField; units=SI.specific_energy),
    omegaf = work_field(FaceScalarField; units=SI.frequency),
    klf = work_field(FaceScalarField; units=SI.specific_energy),
    nutf = FieldSpec(FaceScalarField; units=SI.kinematic_viscosity, solved=false, output=false),
    y = FieldSpec(ScalarField; units=SI.distance, solved=false, predicted=false),
)

dependencies(::Type{<:KOmegaLKE}) = (:U, :nu, :nuf, :rho, :rhof, :mdotf)

function setup(model::KOmegaLKE, state)
    (; k, omega, kl, kf, omegaf, klf, nut, nutf, y, nu, nuf, U, rho, rhof, mdotf, region) = state
    weighted(x) = @field rho*x
    (; Comega1, Comega2, Cmu, Cv, sigma_k, sigma_d, sigma_kl, sigma_omega) = model
    @info "Initialising k-ω LKE model..."
    m = mesh(region)
    TF = eltype(k.values)
    ϵ, ϵU, c23 = TF(1e-15), sqrt(eps(TF)), TF(2/3)
    γ = ScalarField(m)
    η = model.C1*tanh(model.C2*model.Tu^model.C3 + model.C4)
    # raw gradients for the cross-diffusion, bound first: the convection's limited copies read them
    ∇k = bind!(region, grad(k; limited=false, buffer=kf))
    ∇ω = bind!(region, grad(omega; limited=false, buffer=omegaf))
    ∇U = bind!(region, grad(U))
    # flow state of the current velocity
    G = ∇U.result
    divU, S2, Ω = @field(tr(G)), @field(_devS2(G)), @field(sqrt(2*magsqr(skew(G)))) # S2 is also the production per unit νt
    normU = @field sqrt(magsqr(U))
    ReΛ = @field max(normU, ϵU)*y/nu
    PkL, DkL = @field(_PkL(S2, η, nu, kl, y, ReΛ)), @field(2*nu/y^2)
    Pω, Dω = @field(Comega1*S2 - c23*Comega1*divU*omega), @field(Comega2*omega)
    CD = @field max((sigma_d/(max(omega, ϵ)^2))*(∇k.result ⋅ ∇ω.result), 0)
    Pk = ScalarField(m) # stored: wall functions set it in their cells
    Dk = @field Cmu*γ*omega
    # diffusivities (Medina et al. 2018, Eqs. 22-23): boundary faces evaluate them at the boundary values
    laminar(ν, kl, y) = @field ν + sigma_kl*sqrt(max(kl, 0))*y
    turbulent(σ, ν, γ, k, ω) = @field ν + σ*γ*max(k, 0)/max(ω, ϵ)
    γb = BoundaryCell(γ, m)
    klface, ωface = bind!(region, face(kl; buffer=klf)), bind!(region, face(omega; buffer=omegaf))
    νf = FaceScalarField(m) # each diffusivity is interpolated just before its equation is solved
    νkL = bind!(region, face(laminar(nu, kl, y); bcs=laminar(nuf, klf, BoundaryCell(y, m)), buffer=νf))
    νω = bind!(region, face(turbulent(sigma_omega, nu, γ, k, omega); bcs=turbulent(sigma_omega, nuf, γb, kf, omegaf), buffer=νf))
    νk = bind!(region, face(turbulent(sigma_k, nu, γ, k, omega); bcs=turbulent(sigma_k, nuf, γb, kf, omegaf), buffer=νf))
    kl_eqn = Equation(Time(rho, kl) + Divergence(mdotf, kl) - Laplacian(@field(rhof*νkL), kl) + Si(weighted(DkL), kl) == Source(weighted(PkL));
        region, relaxation=MatrixRelaxation())
    k_eqn = Equation(Time(rho, k) + Divergence(mdotf, k) - Laplacian(@field(rhof*νk), k) + Si(weighted(Dk), k) == Production(rho, Pk);
        region, relaxation=MatrixRelaxation())
    ω_eqn = Equation(Time(rho, omega) + Divergence(mdotf, omega) - Laplacian(@field(rhof*νω), omega) + Si(weighted(Dω), omega)
        - Si(weighted(CD), omega) == Source(weighted(Pω)); region, relaxation=MatrixRelaxation())
    wall_distance!(region, y, model.wall_distance)
    (; kl_eqn, k_eqn, ω_eqn, γ, Pk, divU, η, S2, Ω, normU, ReΛ, νkL, νω, νk, klface, ωface, ∇k, ∇ω, ∇U,
        nutface=bind!(region, face(nut; buffer=nutf)))
end

# laminar kinetic energy production (Medina et al. 2018); its limit 0 at kl = 0 (a laminar start)
@inline function _PkL(S2, η, ν, kl, y, ReΛ)
    TF = typeof(kl)
    kl > 0 || return zero(kl)
    ReΥ = sqrt(sqrt(2*ν^2*kl/(y^2)))*y/ν
    sqrt(S2)*η*kl*ReΥ^TF(-1.3)*ReΛ^TF(0.5)
end
# laminar viscosity; none in a field at rest (start-up: S2 and |U| not yet computed)
@inline _νL(PkL, S2, normU, y) = (d = max(S2, (normU/y)^2); d > 0 ? PkL/d : zero(d))

# turbulent kinetic energy production, damped near walls and limited
@inline function _Pk(k, ω, ν, γ, S2, divU, Cmu, Cv)
    TF = typeof(k)
    ϵ = TF(1e-15)
    ω⁺, k⁺ = max(ω, ϵ), max(k, ϵ)
    fv = 1 - exp(-sqrt(k⁺/(max(ν, ϵ)*ω⁺))/Cv)
    min(fv*(k⁺/ω⁺)*S2*γ, 20*Cmu*k⁺*ω) - TF(2/3)*divU*k
end

# intermittency from the laminar kinetic energy
@inline function _γ(ν, kl, y, S2, normU, ReΛ, Ω, η, Ccrit)
    TF = typeof(kl)
    ϵ = TF(1e-15)
    νL = _νL(_PkL(S2, η, ν, kl, y, ReΛ), S2, normU, y)
    ReL = min(kl/max(min(ν, νL), ϵ)/max(Ω, ϵ), TF(5000))
    min(ReL^2, Ccrit)/Ccrit
end

function update!(model::Bound{<:KOmegaLKE})
    (; k, omega, kl, y, klface, ωface, nu, kl_eqn, k_eqn, ω_eqn, ∇k, ∇ω) = model
    refresh!(model.∇U)
    (; γ, Pk, divU, η, S2, Ω, normU, ReΛ, νkL, νω, νk) = model
    (; Ccrit, Cmu, Cv) = model.params
    @. γ = _γ(nu, kl, y, S2, normU, ReΛ, Ω, η, Ccrit)
    boundary_values!(klface)
    interpolate!(νkL)
    solve!(kl_eqn)

    grad!(∇ω) # omegaf
    grad!(∇k) # kf
    interpolate!(νω)
    solve!(ω_eqn)

    @. Pk = _Pk(k, omega, nu, γ, S2, divU, Cmu, Cv)
    boundary_values!(ωface) # omega was just solved
    interpolate!(νk)
    solve!(k_eqn)
    eddy_viscosity!(model)
end

derived!(model::Bound{<:KOmegaLKE}) = eddy_viscosity!(model)

# laminar plus turbulent eddy viscosity from k, omega and kl
function eddy_viscosity!(model::Bound{<:KOmegaLKE})
    (; k, omega, kl, nut, y, nu, Ω, normU, S2, ReΛ, η) = model
    (; CSS) = model.params
    ϵ = value_type(nut)(1e-15)
    @. nut = exp(-(CSS*nu*Ω/max(k, ϵ))^2)*(max(k, ϵ)/max(omega, ϵ)) + _νL(_PkL(S2, η, nu, kl, y, ReΛ), S2, normU, y)
    face_viscosity!(model.nutface)
end
