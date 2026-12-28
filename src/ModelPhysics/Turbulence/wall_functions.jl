export AbstractWallFunction, KWallFunction, OmegaWallFunction, NutWallFunction, NutMixingLengthWallFunction

# NEW SECTION: the log law of the wall

struct LogLaw{F<:Real}
    kappa::F
    E::F
    cmu::F
    beta1::F
    yPlusLam::F # where the laminar and the log profile meet
end
Adapt.@adapt_structure LogLaw
LogLaw(; kappa=0.41, E=9.8, cmu=0.09, beta1=0.075) = LogLaw(promote(kappa, E, cmu, beta1, y_plus_laminar(E, kappa))...)
convert_value(::Type{T}, w::LogLaw) where T = LogLaw(ntuple(i -> convert(eltype(T), getfield(w, i)), Val(5))...)

y_plus_laminar(E, kappa) = foldl((y, _) -> log(max(y*E, 1.0))/kappa, 1:10; init=11.0)
ω_vis(nu, y, beta1) = 6*nu/(beta1*y^2)
ω_log(k, y, cmu::T, kappa) where T = sqrt(k)/(cmu^T(0.25)*kappa*y)
y_plus(k, nu, y, cmu::T) where T = cmu^T(0.25)*y*sqrt(k)/nu
nut_wall(nu, yplus, kappa, E::T) where T = max(nu*(yplus*kappa/log(max(E*yplus, T(1.0 + 1e-4))) - one(T)), zero(T))

"""
    AbstractWallFunction

The boundary conditions that replace the resolution of a turbulent boundary layer by the log law of the wall.
"""
abstract type AbstractWallFunction <: AbstractBoundary end

# NEW SECTION: k, the production in the wall cell

struct KWallFunction{P,V} <: AbstractWallFunction
    patch::P
    value::V
end
KWallFunction(patch::Symbol; law...) = KWallFunction(patch, LogLaw(; law...))

@maths boundary_law(::KWallFunction) = Gradient(0)

@maths function cell_source((; U, Uf, k, nu, normal, delta, value)::KWallFunction, ::Production)
    (; kappa, cmu, E, yPlusLam) = value
    yplus = y_plus(k, nu, delta, cmu)
    ∂U∂n = norm(tangential(U - Uf, normal))/delta
    yplus > yPlusLam ? (nu + nut_wall(nu, yplus, kappa, E))*∂U∂n*ω_log(k, delta, cmu, kappa)*sqrt(cmu) : zero(delta)
end

# NEW SECTION: ω, fixed in the wall cell

struct OmegaWallFunction{P,V} <: AbstractWallFunction
    patch::P
    value::V
end
OmegaWallFunction(patch::Symbol; law...) = OmegaWallFunction(patch, LogLaw(; law...))

@maths boundary_law(::OmegaWallFunction) = LaggedValue()

@maths function cell_constraint((; k, nu, delta, value)::OmegaWallFunction)
    (; kappa, beta1, cmu, yPlusLam) = value
    y_plus(k, nu, delta, cmu) > yPlusLam ? ω_log(k, delta, cmu, kappa) : ω_vis(nu, delta, beta1)
end

# NEW SECTION: νt at the wall face

struct NutWallFunction{P,V} <: AbstractWallFunction
    patch::P
    value::V
end
NutWallFunction(patch::Symbol; law...) = NutWallFunction(patch, LogLaw(; law...))

@maths y_plus((; k, nu, delta, value)::NutWallFunction, here) = y_plus(k, nu, delta, value.cmu)

# the wall model of LES, which needs no k
struct NutMixingLengthWallFunction{P,V} <: AbstractWallFunction
    patch::P
    value::V
end
NutMixingLengthWallFunction(patch::Symbol; kappa=0.41, E=9.8) = NutMixingLengthWallFunction(patch, LogLaw(; kappa, E))

@maths cell_value((; here, self)::NutMixingLengthWallFunction) = log_layer_nut(self, here)

# of the friction velocity of the log law at the tangential velocity of the cell over the wall, by Newton
@maths function y_plus((; U, Uf, nu, normal, delta, value)::NutMixingLengthWallFunction, here)
    (; kappa, E) = value
    T = typeof(delta)
    Ut = norm(tangential(U - Uf, normal))
    u_tau = sqrt(nu*Ut/delta + T(1e-20))
    for _ in 1:10
        lv = log(max(E*u_tau*delta/nu, T(1.0 + 1e-4)))
        u_tau = max(u_tau + (Ut*kappa - u_tau*lv)/(lv + one(T)), T(1e-20))
    end
    u_tau*delta/nu
end

# νt of the log law; `nothing` in the viscous sublayer
const LogLayerNut = Union{NutWallFunction,NutMixingLengthWallFunction}
@maths boundary_law((; delta, here, self)::LogLayerNut) = Value(something(log_layer_nut(self, here), zero(delta)))
@maths function log_layer_nut((; nu, value, self)::LogLayerNut, here)
    (; kappa, E, yPlusLam) = value
    yplus = y_plus(self, here)
    yplus > yPlusLam ? nut_wall(nu, yplus, kappa, E) : nothing
end
