export KOmegaSST

# Menter, F. R., Kuntz, M. and Langtry, R., Ten years of industrial experience with the SST turbulence model, 2003

"""
    KOmegaSST(; beta_plus=0.09, alpha1=0.31, sigma_k1=0.85, sigma_k2=1.0, sigma_omega1=0.5, sigma_omega2=0.856,
        beta1=0.075, beta2=0.0828, gamma1=5/9, gamma2=0.44, wall_distance=MeshWave())

Menter's k-ω SST model. Owns `k`, `omega` (solved), `nut`, `nutf` and the wall distance `y` to the wall patches of `U`
(`wall_distance`: `MeshWave()` or `Poisson()`).
"""
@kwdef struct KOmegaSST{T,D} <: AbstractRANSModel
    beta_plus::T = 0.09
    alpha1::T = 0.31
    sigma_k1::T = 0.85
    sigma_k2::T = 1.0
    sigma_omega1::T = 0.5
    sigma_omega2::T = 0.856
    beta1::T = 0.075
    beta2::T = 0.0828
    gamma1::T = 5/9 # Menter (2003), not derived from the others
    gamma2::T = 0.44
    wall_distance::D = MeshWave()
end

fields(::KOmegaSST) = (
    k = FieldSpec(ScalarField; units=SI.specific_energy, bounds=NeighbourAverage()),
    omega = FieldSpec(ScalarField; units=SI.frequency, bounds=NeighbourAverage()),
    nut = FieldSpec(ScalarField; units=SI.kinematic_viscosity, solved=false),
    kf = work_field(FaceScalarField; units=SI.specific_energy),
    omegaf = work_field(FaceScalarField; units=SI.frequency),
    nutf = FieldSpec(FaceScalarField; units=SI.kinematic_viscosity, solved=false, output=false),
    y = FieldSpec(ScalarField; units=SI.distance, solved=false, predicted=false),
)

dependencies(::Type{<:KOmegaSST}) = (:U, :nu, :nuf, :rho, :rhof, :mdotf)

function setup(model::KOmegaSST, state)
    (; k, omega, kf, omegaf, nut, nutf, y, nu, nuf, U, rho, rhof, mdotf, region) = state
    (; beta_plus, alpha1, sigma_k1, sigma_k2, sigma_omega1, sigma_omega2, beta1, beta2, gamma1, gamma2) = model
    Pk, Dk, F1, SF2 = ntuple(_ -> ScalarField(mesh(region)), 4)
    F1f = FaceScalarField(mesh(region))
    # raw gradients for the cross-diffusion, bound first: the convection's limited copies read them
    ∇k = bind!(region, grad(k; limited=false, buffer=kf))
    ∇ω = bind!(region, grad(omega; limited=false, buffer=omegaf))
    ∇U = bind!(region, grad(U))
    S2, ∇k∇ω = @field(_S2(∇U.result)), @field(∇k.result ⋅ ∇ω.result)
    # read by the ω equation right after F1 and SF2 are set
    Dω = @field rho*_blend(F1, beta1, beta2)*omega
    CD = @field 2*(F1 - 1)*rho*sigma_omega2*∇k∇ω/omega/omega
    Pω = @field rho*_blend(F1, gamma1, gamma2)*min(S2, (10/alpha1)*beta_plus*omega*max(alpha1*omega, SF2)) # limited
    μk = @field rhof*(nuf + _blend(F1f, sigma_k1, sigma_k2)*nutf)
    μω = @field rhof*(nuf + _blend(F1f, sigma_omega1, sigma_omega2)*nutf)
    k_eqn = Equation(Time(rho, k) + Divergence(mdotf, k) - Laplacian(μk, k) + Si(Dk, k) == Production(rho, Pk); region)
    ω_eqn = Equation(Time(rho, omega) + Divergence(mdotf, omega) - Laplacian(μω, omega) + Si(Dω, omega) + Si(CD, omega)
        == Source(Pω); region)
    wall_distance!(region, y, model.wall_distance)
    (; k_eqn, ω_eqn, Pk, Dk, S2, ∇k∇ω, F1, SF2, F1face=bind!(region, face(F1; buffer=F1f)), ∇k, ∇ω, ∇U, nutface=bind!(region, face(nut; buffer=nutf)))
end

# the SST blending of two coefficients by F
@inline _blend(F, a, b) = a*F + (1 - F)*b
# F2 S, the strain-rate limiter of the eddy viscosity (Menter 2003): νt = a1 k / max(a1 ω, F2 S)
@inline function _SF2(S2, k, ω, y, ν, β⁺)
    TF = typeof(k)
    arg2 = min(max(2*sqrt(max(k, eps(TF)))/(β⁺*ω*y), 500*ν/(y^2*ω)), TF(100))
    tanh(arg2^2)*sqrt(S2)
end

# the blending F1, one in the boundary layer
@inline function _F1(∇k∇ω, k, ω, y, ν, β⁺, σω2)
    TF = typeof(k)
    CDkω = max(2*σω2*∇k∇ω/ω, TF(1e-10))
    arg1 = min(max(sqrt(max(k, eps(TF)))/(β⁺*ω*y), 500*ν/(ω*y^2)), 4*σω2*k/(CDkω*y^2), TF(10))
    tanh(arg1^4)
end

function update!(model::Bound{<:KOmegaSST})
    (; k, omega, nut, y, rho, nu, k_eqn, ω_eqn, ∇U, ∇k, ∇ω, S2, ∇k∇ω, Pk, Dk, F1, SF2, F1face) = model
    (; beta_plus, sigma_omega2) = model.params
    grad!((∇ω, ∇k))
    refresh!(∇U)
    @. SF2 = _SF2(S2, k, omega, y, nu, beta_plus)
    @. F1 = _F1(∇k∇ω, k, omega, y, nu, beta_plus, sigma_omega2)
    @. Dk = rho*beta_plus*omega
    @. Pk = min(S2*nut, 10*beta_plus*k*omega)
    interpolate!(F1face)
    kept!(∇k, ∇ω) do # computed above
        solve!(ω_eqn)
        solve!(k_eqn)
    end
    eddy_viscosity!(model)
end

# at start-up the limiter F2 S from the initial fields
function derived!(model::Bound{<:KOmegaSST})
    (; k, omega, y, nu, ∇U, S2, SF2) = model
    (; beta_plus) = model.params
    refresh!(∇U)
    @. SF2 = _SF2(S2, k, omega, y, nu, beta_plus)
    eddy_viscosity!(model)
end

function eddy_viscosity!(model::Bound{<:KOmegaSST})
    (; k, omega, nut, nutface, SF2) = model
    (; alpha1) = model.params
    @. nut = alpha1*k/max(alpha1*omega, SF2)
    face_viscosity!(nutface)
end
