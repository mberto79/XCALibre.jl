export AbstractLaw, Polynomial, LogPolynomial, Tabulated, Sutherland, cryogenic_properties

"""
    AbstractLaw

Supertype of property laws: a material property as a function of fields, evaluated pointwise as `law(x...)` in the
precision of `x`. A law declares the fields it reads with `dependencies` (`Polynomial(:T, ...)` reads `T`); its
material evaluates it in every cell. A law of the specific heat may define `integral(law, a, b)` in closed form
(the default integrates it numerically). `XCALibre.Testing.test_material` checks a material with laws.
"""
abstract type AbstractLaw end

# a property given as a constant or a law: its value in cell i, from the fields `x` the law reads
law_inputs(::Real, m, at=identity) = ()
law_inputs(law::AbstractLaw, m, at=identity) = map(n -> getproperty(m, at(n)), dependencies(law))
@inline value_at(c::Real, x, i) = c
@inline value_at(law::AbstractLaw, x, i) = law(map(xi -> @inbounds(xi[i]), x)...)

# f = law in every cell; nothing to do for a constant (a ConstantScalar set at bind)
evaluate!(f, ::Real, m) = nothing
function evaluate!(f, law::AbstractLaw, m)
    x = law_inputs(law, m)
    foreach_cell(f) do i
        @inbounds f[i] = value_at(law, x, i)
    end
end

# the laws among `x`: a law, the parameters of a material or model (phases included), tuples of them
laws(x) = ()
laws(law::AbstractLaw) = (law,)
laws(xs::Union{Tuple,NamedTuple}) = Tuple(l for x ∈ xs for l ∈ laws(x))
laws(m::AbstractModel) = laws(Tuple(getfield(m, n) for n ∈ fieldnames(typeof(m))))

_coefficients(x, cs) = map(c -> oftype(x, c), cs)

# NEW SECTION: integrals and their inverse (enthalpy from cₚ, temperature from enthalpy)

"""
    integral(law, a, b)

∫ₐᵇ law dx; a constant `c` gives `c (b - a)`. Laws define it in closed form where they have one; the default is
16-point Gauss-Legendre in `ln x` (laws of a positive variable, a temperature).
"""
integral(c::Real, a, b) = oftype(b, c)*(b - a)
# ∫ₐᵇ f dx = ∫₀^ln(b/a) f(a eᵛ) a eᵛ dv on 4 panels: 1e-12 for the cryogenic fits from 298.15 K down to 4 K
function integral(law::AbstractLaw, a, b)
    h = log(b/a)/8 # half a panel; a, b > 0
    F = zero(b)
    for p ∈ 0:3, j ∈ 1:16
        y = a*exp(h*(2p + 1 + oftype(b, GL_NODES[j])))
        F += oftype(b, GL_WEIGHTS[j])*law(y)*y
    end
    F*h
end

const GL_NODES, GL_WEIGHTS = map(Tuple, gauss_legendre(16))

# b with integral(law, a, b) = y for a positive law: Newton from `guess`, halving a step to where x or the law (a fit beyond
# its range) is not positive, until the residual (quadrature round-off) or the step is at round-off; a converged guess is
# returned unchanged, and NaN, which ends the run, where there is no answer
inverse_integral(c::Real, a, y, guess) = y/oftype(y, c) + a
function inverse_integral(law, a, y, guess)
    x = guess > 0 && law(guess) > 0 ? guess : a
    c, dx = law(x), zero(x)
    for _ ∈ 1:50
        r = integral(law, a, x) - y
        abs(r) ≤ 16eps(abs(y)) && return x
        dx = r/c
        for _ ∈ 1:60
            x - dx > 0 && (c = law(x - dx)) > 0 && break
            dx /= 2
        end
        c > 0 || return oftype(x, NaN)
        x -= dx
        abs(dx) ≤ 4eps(abs(x)) && return x
    end
    abs(dx) ≤ sqrt(eps(typeof(x)))*x ? x : oftype(x, NaN)
end

"""
    Offset(law, c)

The law `law(x) + c`, written `law + c` or `law - c` (`cp - R`, the cᵥ of an ideal gas).
"""
struct Offset{L,C} <: AbstractLaw
    law::L
    c::C
end
Base.:+(law::AbstractLaw, c::Real) = Offset(law, c)
Base.:-(law::AbstractLaw, c::Real) = Offset(law, -c)
dependencies(o::Offset) = dependencies(o.law)
(o::Offset)(x...) = o.law(x...) + oftype(first(x), o.c)
integral(o::Offset, a, b) = integral(o.law, a, b) + oftype(b, o.c)*(b - a)

# wa a + wb b of two laws or constants (the heat capacity of a mixture)
struct WeightedSum{A,B,W} <: AbstractLaw
    a::A
    b::B
    wa::W
    wb::W
end
@inline weighted_sum(a::Real, b::Real, wa, wb) = oftype(wa, a)*wa + oftype(wb, b)*wb
@inline weighted_sum(a, b, wa, wb) = WeightedSum(a, b, wa, wb)
dependencies(s::WeightedSum) = Tuple(union(map(dependencies, laws((s.a, s.b)))...))
@inline (s::WeightedSum)(x) = weighted_sum(value_at(s.a, (x,), 1), value_at(s.b, (x,), 1), s.wa, s.wb)
@inline integral(s::WeightedSum, a, b) = weighted_sum(integral(s.a, a, b), integral(s.b, a, b), s.wa, s.wb)

"""
    Polynomial(:T, coeffs)

The law `c₁ + c₂ T + c₃ T² + ...` of the field named first (`coeffs` in SI, ascending powers).
"""
struct Polynomial{V,C<:Tuple} <: AbstractLaw
    coeffs::C
end
Polynomial(v::Symbol, coeffs) = (c = _law_coefficients(Polynomial, coeffs); Polynomial{v,typeof(c)}(c))
_law_coefficients(law, coeffs) =
    isempty(coeffs) ? throw(ArgumentError("$law takes one or more coefficients")) : Tuple(map(float, coeffs))
dependencies(::Type{<:Polynomial{V}}) where V = (V,)
(law::Polynomial)(x) = evalpoly(x, _coefficients(x, law.coeffs))
integral(law::Polynomial, a, b) = _primitive(law, b) - _primitive(law, a)
_primitive(law::Polynomial{V,C}, x) where {V,C} = x*evalpoly(x, ntuple(i -> oftype(x, law.coeffs[i])/i, Val(fieldcount(C))))

"""
    LogPolynomial(:T, coeffs)

The law `log₁₀ y = c₁ + c₂ log₁₀T + c₃ (log₁₀T)² + ...` of the field named first, the form of the NIST cryogenic
fits (`cryogenic_properties`).
"""
struct LogPolynomial{V,C<:Tuple} <: AbstractLaw
    coeffs::C
end
LogPolynomial(v::Symbol, coeffs) = (c = _law_coefficients(LogPolynomial, coeffs); LogPolynomial{v,typeof(c)}(c))
dependencies(::Type{<:LogPolynomial{V}}) where V = (V,)
(law::LogPolynomial)(x) = exp10(evalpoly(log10(x), _coefficients(x, law.coeffs)))

"""
    Tabulated(:T, xs, ys)

The piecewise-linear law through the points `(xs[i], ys[i])` of the field named first (`xs` increasing), constant
beyond the ends.
"""
struct Tabulated{V,N,F} <: AbstractLaw
    xs::SVector{N,F}
    ys::SVector{N,F}
end
function Tabulated(v::Symbol, xs, ys)
    N = length(xs)
    N == length(ys) && N ≥ 2 || throw(ArgumentError("Tabulated takes two or more points, as many xs as ys"))
    all(>(0), diff(collect(xs))) || throw(ArgumentError("Tabulated takes increasing xs"))
    Tabulated{v,N,Float64}(SVector{N}(float.(xs)), SVector{N}(float.(ys)))
end
dependencies(::Type{<:Tabulated{V}}) where V = (V,)
function (law::Tabulated{V,N})(x) where {V,N}
    xs, ys = _coefficients(x, Tuple(law.xs)), _coefficients(x, Tuple(law.ys))
    i = 1
    for j ∈ 2:N-1
        x ≥ xs[j] && (i = j)
    end
    _segment(xs, ys, i, clamp(x, xs[i], xs[i+1]))
end
# the line through points i and i + 1 at x
@inline _segment(xs, ys, i, x) = ys[i] + (x - xs[i])/(xs[i+1] - xs[i])*(ys[i+1] - ys[i])
integral(law::Tabulated, a, b) = _primitive(law, b) - _primitive(law, a)
# from xs[1]: the trapezia below x, the part of the one holding x and the constant ends
function _primitive(law::Tabulated{V,N}, x) where {V,N}
    xs, ys = _coefficients(x, Tuple(law.xs)), _coefficients(x, Tuple(law.ys))
    F = zero(x)
    for i ∈ 1:N-1
        b = max(xs[i], min(x, xs[i+1]))
        F += (b - xs[i])*(ys[i] + _segment(xs, ys, i, b))/2
    end
    F + (x < xs[1] ? (x - xs[1])*ys[1] : zero(x)) + (x > xs[N] ? (x - xs[N])*ys[N] : zero(x))
end

"""
    Sutherland(; mu_ref, T_ref, S)

Sutherland's law of the dynamic viscosity, μ = μ_ref (T/T_ref)^(3/2) (T_ref + S)/(T + S). Reads `T`.
"""
struct Sutherland{M,T,S} <: AbstractLaw
    mu_ref::M
    T_ref::T
    S::S
end
Sutherland(; mu_ref, T_ref, S) = Sutherland(_float(mu_ref), _float(T_ref), _float(S))
dependencies(::Type{<:Sutherland}) = (:T,)
units(::Type{<:Sutherland}) = (mu_ref=SI.dynamic_viscosity, T_ref=SI.temperature, S=SI.temperature_difference)
function (law::Sutherland)(T)
    mu_ref, T_ref, S = _coefficients(T, (law.mu_ref, law.T_ref, law.S))
    mu_ref*(T/T_ref)^oftype(T, 3/2)*(T_ref + S)/(T + S)
end

_float(x::Real) = float(x) # a quantity converts exactly at bind
_float(x) = x

"""
    cryogenic_properties(metal)

The conductivity and specific heat of `:aluminium`, `:steel` or `:copper` between 4 and 300 K as laws of `T`,
`(cp = LogPolynomial(...), kappa = LogPolynomial(...))`, fits of the NIST cryogenic material properties database
(Marquardt et al., 2002): `ConductingSolid(; rho = 2700.0, cryogenic_properties(:aluminium)...)`.
"""
cryogenic_properties(metal::Symbol) = haskey(CRYOGENIC, metal) ?
    map(c -> LogPolynomial(:T, c), CRYOGENIC[metal]) :
    throw(ArgumentError("cryogenic_properties knows $(join(keys(CRYOGENIC), ", ")), not $metal"))

const CRYOGENIC = (
    aluminium = (
        cp=(46.6467, -314.292, 866.662, -1298.30, 1162.27, -637.795, 210.351, -38.3094, 2.96344),
        kappa=(0.07918, 1.09570, -0.07277, 0.08084, 0.02803, -0.09464, 0.04179, -0.00571, 0.0)),
    steel = (
        cp=(22.0061, -127.5528, 303.6470, -381.0098, 274.0328, -112.9212, 24.7593, -2.239153, 0.0),
        kappa=(-1.4087, 1.3982, 0.2543, -0.6260, 0.2334, 0.4256, -0.4658, 0.1650, -0.0199)),
    copper = (
        cp=(-1.91844, -0.15973, 8.61013, -18.99640, 21.96610, -12.73280, 3.54322, -0.37970, 0.0),
        kappa=(-0.50015, 1.93190, -1.69540, 0.71218, 1.27880, -1.61450, 0.68722, -0.10501, 0.0)),
)
