# NEW SECTION: terms and equations

apply(r::Region, K::Type{Time}, args...) = Time(map(_coefficient, args)...)
apply(r::Region, K::Type{Divergence}, ϕ, φ; kw...) = Divergence(ϕ, φ; kw...)
apply(r::Region, K::Type{Laplacian}, Γ, φ; kw...) = Laplacian(at_faces(r, _coefficient(Γ)), φ; kw...)
apply(r::Region, K::Type{Si}, S, φ) = Si(_coefficient(S), φ)
apply(r::Region, K::Type{FaceFlux}, ϕ, φ) = FaceFlux(ϕ, φ)
apply(r::Region, K::Type{Source}, S) = Source(S)
apply(r::Region, K::Type{Production}, ρ, S) = Production(ρ, apply(r, stored, S))
function apply(r::Region, K::Type{ViscousStress}, μ, U)
    μf = at_faces(r, _coefficient(μ))
    Simulate.cell_view!(r, μf, _coefficient(μ))
    ViscousStress(μf, U)
end
_coefficient(x::Number) = ConstantScalar(x)
_coefficient(x) = x

const Posable = Union{AnyTerm,AnySource}
apply(r::Region, f::Union{typeof(+),typeof(-)}, a::Posable, b::Posable) = f(a, b)
apply(r::Region, ::typeof(-), a::Posable) = -a
apply(r::Region, ::typeof(==), a::AnyTerm, b) = a == _source(b)
_source(s::AnySource) = s
_source(n::Integer) = n
_source(x) = Source(_done(x))

# an equation posed in a region: bound once, with every value it reads
struct Posed{E,D}
    equation::E
    description::D
    reads::Vector{Any}
end
_unknown(d::Model) = first(t.phi for t ∈ d.terms if !(t isa Equations.Marked))
_elliptic(d::Model) = all(t -> Equations._kind(t) === :Laplacian, d.terms)
function posed(r::Region, d::Model; kw...)
    p = _cached(r, :posed, _unknown(d), typeof(d)) do
        φ = _unknown(d)
        for s ∈ d.sources
            x = source_field(s)
            x isa ConstantScalar || (value_like(x) isa Number) == (φ isa AbstractScalarField) ||
                throw(ArgumentError("the source of $(_name(r, φ)) is a $(value_like(x) isa Number ? "scalar" : "vector"), its unknown a $(φ isa AbstractScalarField ? "scalar" : "vector")"))
        end
        options = _elliptic(d) ? (; relaxation=nothing) : (;)
        n = _name(r, φ)
        φ isa VectorField && _gradient(r, φ) # with the face values the conditions of others read
        e = Equation(_with_schemes(r, n, d); region=r, options..., kw...)
        foreach(g -> g isa Grad && made_by!(() -> grad!(g), g.result, g.field, g.bcs, g.raw), e.gradients)
        fields = Any[]
        visit(x -> push!(fields, x), (map(t -> t.flux, d.terms), d.sources, e.bcs))
        Posed(e, d, unique(objectid ∘ root, fields))
    end
    p.description === d || error("the prototype does not bind an equation again whose constants changed")
    p
end
_with_schemes(r, n, d) = haskey(get(r.cache, :default_schemes, (;)), n) && !_given(r, n) ?
    Model{length(d.terms),length(d.sources)}(map(t -> Equations._kind(t) === :Divergence ? Divergence(t.flux, t.phi; scheme=r.cache[:default_schemes][n].divergence) : t, d.terms), d.sources) : d
function _refresh_reads!(p::Posed)
    for φ ∈ p.reads
        m = maker(φ)
        isnothing(m) || current!(m)
    end
end

function apply(r::Region, ::typeof(solve!), d::Model; force=nothing, reference=nothing, kw...)
    p = posed(r, d; kw...)
    RECORDING[] && return nothing
    _refresh_reads!(p)
    if isnothing(force)
        solve!(p.equation; reference)
    else
        refresh_reads!(force)
        solve!(p.equation, Source(force); reference)
    end
    _refresh_own_flux(p)
end
_refresh_own_flux(p) = nothing
function apply(r::Region, ::typeof(advance!), d::Model; kw...)
    p = posed(r, d; integrator=FEuler(), kw...)
    RECORDING[] && return nothing
    _refresh_reads!(p)
    advance!(p.equation)
    nothing
end

# the flux of what an equation solved; added to a face field in place, as its matrix balances it
struct SolvedFlux{E}
    equation::E
end
struct WithFlux{F,E}
    field::F
    equation::E
end
apply(r::Region, ::typeof(+), ϕ::FaceScalarField, s::SolvedFlux) = WithFlux(ϕ, s.equation)
apply(r::Region, ::typeof(+), s::SolvedFlux, ϕ::FaceScalarField) = WithFlux(ϕ, s.equation)
function store!(r::Region, φ::FaceScalarField, x::WithFlux)
    RECORDING[] && return φ
    φ === x.field || store!(r, φ, x.field)
    add_flux!(φ, x.equation)
    wrote!(φ)
    φ
end
function apply(r::Region, ::typeof(flux), d::Model)
    p = r.cache[(:posed, _unknown(d), typeof(d))]
    p.equation.method isa Equations.LinearSolve || return p.equation.method.fluxes
    SolvedFlux(p.equation)
end

"""
    H, r = eliminate(momentum, ϕ)

The velocity of a momentum equation in terms of the pressure, `U = H - r∇p`; `ϕ` its flux, kept from step to step.
"""
function eliminate end
function apply(r::Region, ::typeof(eliminate), d::Model, ϕ; memory=FullFluxMemory())
    e = posed(r, d).equation
    m = _cached(r, :elimination, e.unknown) do
        m = Elimination(e; region=r, flux=ϕ, memory)
        r.cache[(:at_faces, m.r)] = m.rf
        r.cache[(:eliminated, m.H)] = m
        made_by!(() -> H!(m.H, e), m.H, e.unknown, _matrix(e))
        track(m.rf)
        m
    end
    RECORDING[] || (eliminate!(m); wrote!(m.r); wrote!(m.rf))
    m.H, m.r
end
