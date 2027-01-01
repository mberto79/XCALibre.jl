# Wilcox's k-ω model written twice: as its formulas, the form the package is written in, and with loops over cells and faces, for a model of your own
# that is easier to think of that way. Both are functions marked `@maths`, are bound, run, restart and are tested the same, on every backend, and
# give the same fields. Copy the one you prefer. XCALibre's CI runs this file (test/gate/maths.jl).
using XCALibre, LinearAlgebra
import XCALibre.ModelFramework: fields, update!, derived!

# ∂(ρk)/∂t + ∇⋅(ṁk) - ∇⋅(ρ(ν + σₖνₜ)∇k) = Pₖ - ρβ*ωk,   ∂(ρω)/∂t + ∇⋅(ṁω) - ∇⋅(ρ(ν + σνₜ)∇ω) = ραS² - ρβω²,   νₜ = k/ω
abstract type EitherKOmega <: AbstractRANSModel end
fields(::EitherKOmega) = (
    k = FieldSpec(ScalarField; units=SI.specific_energy, bounds=NeighbourAverage()),
    omega = FieldSpec(ScalarField; units=SI.frequency, bounds=NeighbourAverage()),
    nut = FieldSpec(ScalarField; units=SI.kinematic_viscosity, solved=false),
    nutf = face_values(FaceScalarField, :nut; units=SI.kinematic_viscosity),
)

# NEW SECTION: as formulas

@kwdef struct FormulaKOmega{T} <: EitherKOmega
    β⁺::T = 0.09
    α::T = 0.52
    β::T = 0.072
    σₖ::T = 0.5
    σ::T = 0.5
end

@maths function update!((; k, omega, nut, U, rho, nu, mdotf, β⁺, α, β, σₖ, σ)::FormulaKOmega)
    S² = 2*magsqr(symm(grad(U)))
    solve!(Time(rho, omega) + Divergence(mdotf, omega) - Laplacian(rho*(nu + σ*nut), omega) + Si(rho*β*omega, omega) == rho*α*S²)
    solve!(Time(rho, k) + Divergence(mdotf, k) - Laplacian(rho*(nu + σₖ*nut), k) + Si(rho*β⁺*omega, k) == Production(rho, nut*S²))
end
@maths derived!((; k, omega, nut)::FormulaKOmega) = nut .= k/omega

# NEW SECTION: with loops

@kwdef struct LoopKOmega{T} <: EitherKOmega
    β⁺::T = 0.09
    α::T = 0.52
    β::T = 0.072
    σₖ::T = 0.5
    σ::T = 0.5
end

# what a loop stores are numbers: they stay as they are until the loop runs again, so each quantity is stored after what it reads has changed. The
# diffusivity is that at the faces, where `nut[f]` has the value of the wall function
@maths function update!((; k, omega, nut, U, rho, nu, mdotf, β⁺, α, β, σₖ, σ)::LoopKOmega)
    Γ, destruction, P_ω, P_k = similar(mdotf), similar(k), similar(k), similar(k)
    @cells i begin
        S = symm(grad(U)[i])
        S² = 2*sum(abs2, S)
        P_ω[i] = rho[i]*α*S²
        P_k[i] = nut[i]*S²
        destruction[i] = rho[i]*β*omega[i]
    end
    @faces f begin
        Γ[f] = rho[f]*(nu[f] + σ*nut[f])
    end
    solve!(Time(rho, omega) + Divergence(mdotf, omega) - Laplacian(Γ, omega) + Si(destruction, omega) == P_ω)
    @cells i begin
        destruction[i] = rho[i]*β⁺*omega[i]
    end
    @faces f begin
        Γ[f] = rho[f]*(nu[f] + σₖ*nut[f])
    end
    solve!(Time(rho, k) + Divergence(mdotf, k) - Laplacian(Γ, k) + Si(destruction, k) == Production(rho, P_k))
end
@maths function derived!((; k, omega, nut)::LoopKOmega)
    @cells i begin
        nut[i] = k[i]/omega[i]
    end
end
