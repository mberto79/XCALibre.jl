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

dependencies(::Type{<:KWallFunction}) = (U=:U, Uf=:Uf, k=:k, nu=:nu)
@inline boundary_law(bc::KWallFunction, face, data, step) = Gradient(0)
law_reads_data(::Type{<:KWallFunction}) = false

@inline function cell_source(bc::KWallFunction, ::Production, face, data)
    (; kappa, cmu, E, yPlusLam) = bc.value
    c, y = face.cell, face.delta
    k, nu = data.k[c], data.nu[c]
    yplus = y_plus(k, nu, y, cmu)
    ∂U∂n = norm(tangential(data.U[c] - data.Uf[face.index], face.normal))/y
    yplus > yPlusLam ? (nu + nut_wall(nu, yplus, kappa, E))*∂U∂n*ω_log(k, y, cmu, kappa)*sqrt(cmu) : zero(y)
end

# NEW SECTION: ω, fixed in the wall cell

struct OmegaWallFunction{P,V} <: AbstractWallFunction
    patch::P
    value::V
end
OmegaWallFunction(patch::Symbol; law...) = OmegaWallFunction(patch, LogLaw(; law...))

dependencies(::Type{<:OmegaWallFunction}) = (k=:k, nu=:nu)
@inline boundary_law(bc::OmegaWallFunction, face, data, step) = LaggedValue()
law_reads_data(::Type{<:OmegaWallFunction}) = false

@inline function cell_constraint(bc::OmegaWallFunction, face, data)
    (; kappa, beta1, cmu, yPlusLam) = bc.value
    k, nu, y = data.k[face.cell], data.nu[face.cell], face.delta
    y_plus(k, nu, y, cmu) > yPlusLam ? ω_log(k, y, cmu, kappa) : ω_vis(nu, y, beta1)
end

# NEW SECTION: νt at the wall face

struct NutWallFunction{P,V} <: AbstractWallFunction
    patch::P
    value::V
end
NutWallFunction(patch::Symbol; law...) = NutWallFunction(patch, LogLaw(; law...))

dependencies(::Type{<:NutWallFunction}) = (k=:k, nu=:nu)
@inline y_plus(bc::NutWallFunction, face, data) = y_plus(data.k[face.cell], data.nu[face.cell], face.delta, bc.value.cmu)

# the wall model of LES, which needs no k
struct NutMixingLengthWallFunction{P,V} <: AbstractWallFunction
    patch::P
    value::V
end
NutMixingLengthWallFunction(patch::Symbol; kappa=0.41, E=9.8) = NutMixingLengthWallFunction(patch, LogLaw(; kappa, E))

dependencies(::Type{<:NutMixingLengthWallFunction}) = (U=:U, Uf=:Uf, nu=:nu)
@inline cell_value(bc::NutMixingLengthWallFunction, face, data) = log_layer_nut(bc, face, data)

# of the friction velocity of the log law at the tangential velocity of the cell over the wall, by Newton
@inline function y_plus(bc::NutMixingLengthWallFunction, face, data)
    (; kappa, E) = bc.value
    y, nu = face.delta, data.nu[face.cell]
    T = typeof(y)
    Ut = norm(tangential(data.U[face.cell] - data.Uf[face.index], face.normal))
    u_tau = sqrt(nu*Ut/y + T(1e-20))
    for _ in 1:10
        lv = log(max(E*u_tau*y/nu, T(1.0 + 1e-4)))
        u_tau = max(u_tau + (Ut*kappa - u_tau*lv)/(lv + one(T)), T(1e-20))
    end
    u_tau*y/nu
end

# νt of the log law; `nothing` in the viscous sublayer
const LogLayerNut = Union{NutWallFunction,NutMixingLengthWallFunction}
@inline boundary_law(bc::LogLayerNut, face, data, step) = Value(something(log_layer_nut(bc, face, data), zero(face.delta)))
@inline function log_layer_nut(bc, face, data)
    (; kappa, E, yPlusLam) = bc.value
    yplus = y_plus(bc, face, data)
    yplus > yPlusLam ? nut_wall(data.nu[face.cell], yplus, kappa, E) : nothing
end
