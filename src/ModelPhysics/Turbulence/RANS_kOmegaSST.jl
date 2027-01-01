export KOmegaSST

# Menter, F. R., Kuntz, M. and Langtry, R., Ten years of industrial experience with the SST turbulence model, 2003

"""
    KOmegaSST(; beta_plus=0.09, alpha1=0.31, sigma_k1=0.85, sigma_k2=1.0, sigma_omega1=0.5, sigma_omega2=0.856,
        beta1=0.075, beta2=0.0828, kappa=0.41, walls, wall_distance=MeshWave())

Menter's k-ω SST model. Owns `k`, `omega` (solved), `nut`, `nutf` and the wall distance `y` to the patches `walls`
(`wall_distance`: `MeshWave()` or `Poisson()`). Until 0.8.0 a case gives it as
`RANS{KOmegaSST}(β⁺, α1, σk1, σk2, σω1, σω2, β1, β2, κ, walls, wall_distance)` with those keywords.
"""
@kwdef struct KOmegaSST{T,W,D} <: AbstractRANSModel
    beta_plus::T = 0.09
    alpha1::T = 0.31
    sigma_k1::T = 0.85
    sigma_k2::T = 1.0
    sigma_omega1::T = 0.5
    sigma_omega2::T = 0.856
    beta1::T = 0.075
    beta2::T = 0.0828
    kappa::T = 0.41
    walls::W
    wall_distance::D = MeshWave()
end

RANS{KOmegaSST}(; β⁺=0.09, α1=0.31, σk1=0.85, σk2=1.0, σω1=0.5, σω2=0.856, β1=0.075, β2=0.0828, κ=0.41, walls,
    wall_distance::AbstractWallDistance=MeshWave()) =
    RANS{KOmegaSST}(KOmegaSST(promote(β⁺, α1, σk1, σk2, σω1, σω2, β1, β2, κ)..., walls, wall_distance))

fields(::KOmegaSST) = (
    k = FieldSpec(ScalarField; units=SI.specific_energy, bounds=NeighbourAverage()),
    omega = FieldSpec(ScalarField; units=SI.frequency, bounds=NeighbourAverage()),
    nut = FieldSpec(ScalarField; units=SI.kinematic_viscosity, solved=false),
    kf = FieldSpec(FaceScalarField; units=SI.specific_energy, solved=false, output=false, predicted=false),
    omegaf = FieldSpec(FaceScalarField; units=SI.frequency, solved=false, output=false, predicted=false),
    nutf = FieldSpec(FaceScalarField; units=SI.kinematic_viscosity, solved=false, output=false),
    y = FieldSpec(ScalarField; units=SI.distance, solved=false, predicted=false),
)

dependencies(::Type{<:KOmegaSST}) = (:U, :rho, :rhof, :nu, :nuf, :mdotf)

function setup(model::KOmegaSST, state)
    (; k, omega, kf, omegaf, nut, nutf, y, rho, rhof, nu, nuf, mdotf, U, region) = state
    (; beta_plus, alpha1, sigma_k1, sigma_k2, sigma_omega1, sigma_omega2, beta1, beta2) = model
    TF = eltype(k.values)
    γ1, γ2 = TF(5/9), TF(0.44) # Menter's (2003) γ1 = 5/9, γ2 = 0.44, not derived from β, β⁺, σω and κ
    Pk, Dk, F1, SF2 = ntuple(_ -> ScalarField(mesh(region)), 4)
    F1f = FaceScalarField(mesh(region))
    # raw gradients for the cross-diffusion, bound first: the convection's limited copies read them
    ∇k = bind!(region, grad(k; limited=false, buffer=kf))
    ∇ω = bind!(region, grad(omega; limited=false, buffer=omegaf))
    ∇U = bind!(region, grad(U))
    # read by the ω equation right after the pass that sets F1 and SF2
    Dω = Pointwise((ρ, F, ω) -> ρ*_blend(F, beta1, beta2)*ω, rho, F1, omega)
    CD = Pointwise((F, ρ, gk, gω, ω) -> 2*(F - 1)*ρ*sigma_omega2*(gk⋅gω)/ω/ω, F1, rho, ∇k.result, ∇ω.result, omega)
    Pω = Pointwise((ρ, F, G, ω, SF) -> ρ*_blend(F, γ1, γ2)*min(_S2(G), (10/alpha1)*beta_plus*ω*max(alpha1*ω, SF)),
        rho, F1, ∇U.result, omega, SF2) # production limiter
    μk = Pointwise((ρ, ν, νt, F) -> ρ*(ν + _blend(F, sigma_k1, sigma_k2)*νt), rhof, nuf, nutf, F1f)
    μω = Pointwise((ρ, ν, νt, F) -> ρ*(ν + _blend(F, sigma_omega1, sigma_omega2)*νt), rhof, nuf, nutf, F1f)
    k_eqn = Equation(Time(rho, k) + Divergence(mdotf, k) - Laplacian(μk, k) + Si(Dk, k) == Production(Pk); region)
    ω_eqn = Equation(Time(rho, omega) + Divergence(mdotf, omega) - Laplacian(μω, omega) + Si(Dω, omega) + Si(CD, omega)
        == Source(Pω); region)
    on_geometry!(region, () -> wall_distance!(model.wall_distance, y, mesh(region), model.walls, region.numerics))
    (; k_eqn, ω_eqn, Pk, Dk, F1, SF2, F1f, ∇k, ∇ω, ∇U, nutface=bind!(region, face(nut; bcs=nut, buffer=nutf)))
end

# the SST blending of two coefficients by F
@inline _blend(F, a, b) = a*F + (1 - F)*b
# F2 S, the strain-rate limiter of the eddy viscosity (Menter 2003): νt = a1 k / max(a1 ω, F2 S)
@inline function _SF2(S2, k, ω, y, ν, β⁺)
    TF = typeof(k)
    arg2 = min(max(2*sqrt(max(k, eps(TF)))/(β⁺*ω*y), 500*ν/(y^2*ω)), TF(100))
    tanh(arg2^2)*sqrt(S2)
end

function update!(model::Bound{<:KOmegaSST})
    (; k, omega, nut, y, rho, nu, k_eqn, ω_eqn, ∇U, ∇k, ∇ω, Pk, Dk, F1, SF2, F1f) = model
    (; beta_plus, sigma_omega2) = model.params
    grad!(∇ω)
    grad!(∇k)
    ∇Ur, ∇kr, ∇ωr = ∇U.result, ∇k.result, ∇ω.result
    TF = eltype(k.values)
    ϵ, CDmin, arg1max = eps(TF), TF(1e-10), TF(10) # a captured Type is not isbits on the device
    foreach_cell(k) do i
        @inbounds begin
            S2 = _S2(∇Ur[i])
            SF2[i] = _SF2(S2, k[i], omega[i], y[i], nu[i], beta_plus)
            CDkω = max(2*sigma_omega2*(∇kr[i]⋅∇ωr[i])/omega[i], CDmin)
            arg1 = min(min(max(sqrt(max(k[i], ϵ))/(beta_plus*omega[i]*y[i]), 500*nu[i]/(omega[i]*y[i]^2)),
                4*sigma_omega2*k[i]/(CDkω*y[i]^2)), arg1max)
            F1[i] = tanh(arg1^4)
            Dk[i] = rho[i]*beta_plus*omega[i]
            Pk[i] = rho[i]*min(S2*nut[i], 10*beta_plus*k[i]*omega[i])
        end
    end
    interpolate!(mesh(model.region), F1f, F1)
    solve!(ω_eqn)
    solve!(k_eqn)
    eddy_viscosity!(model)
end

# at start-up the limiter F2 S from the initial fields
function derived!(model::Bound{<:KOmegaSST})
    (; k, omega, y, nu, ∇U, SF2) = model
    (; beta_plus) = model.params
    ∇Ur = ∇U.result
    foreach_cell(k) do i
        @inbounds SF2[i] = _SF2(_S2(∇Ur[i]), k[i], omega[i], y[i], nu[i], beta_plus)
    end
    eddy_viscosity!(model)
end

function eddy_viscosity!(model::Bound{<:KOmegaSST})
    (; k, omega, nut, nutface, SF2) = model
    (; alpha1) = model.params
    foreach_cell(nut) do i
        @inbounds nut[i] = alpha1*k[i]/max(alpha1*omega[i], SF2[i])
    end
    interpolate!(nutface)
end
