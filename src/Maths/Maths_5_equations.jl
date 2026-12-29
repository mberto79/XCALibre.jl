# NEW SECTION: terms and equations

apply(self, K::Type{Time}, args...; from=nothing) = isnothing(from) ? Time(map(_coefficient, args)...) : Incremented(Time(map(_coefficient, args)...), from)
# ∂f(φ)/∂t of a formula of the unknown alone
apply(self, ::Type{Time}, x::Broadcast.Broadcasted) = apply(self, Time, _done(x))
function apply(self, ::Type{Time}, x::Formula)
    k = findall(φ -> !(φ isa Union{ConstantScalar,Live}), x.fields)
    length(k) == 1 || throw(ArgumentError("`Time(f)` takes a formula of the unknown alone; with a coefficient ρ write `Time(ρ, φ)`"))
    Time(FormulaOf{only(k)}(x.f, x.fields), x.fields[only(k)])
end
struct FormulaOf{K,F,X} <: Function
    f::F
    fields::X
end
FormulaOf{K}(f, fields) where K = FormulaOf{K,typeof(f),typeof(map(_constant_of, fields))}(f, map(_constant_of, fields))
_constant_of(x::Union{ConstantScalar,Live}) = x
_constant_of(x) = nothing
@inline ((; f, fields)::FormulaOf{K})(φ) where K = f(ntuple(k -> k == K ? φ : fields[k][1], Val(length(fields)))...)
Adapt.@adapt_structure FormulaOf
function apply(self, ::Type{Divergence}, ϕ, φ; with=nothing, kw...)
    isnothing(with) && return Divergence(_flux_of(self.region, ϕ), φ; kw...)
    ϕ = _flux_of(self.region, ϕ)
    term, Kf = _divergence_with(self.region, ϕ, φ, apply(self, stored, with))
    WithSources(term, -Source(apply(self, div, Formula(*, ϕ, Kf))))
end
apply(self, K::Type{Laplacian}, args...; kw...) = _diffusion(self.region, args...; kw...)
apply(self, K::Type{Si}, S, φ) = Si(_coefficient(S), φ)
apply(self, K::Type{FaceFlux}, ϕ, φ) = FaceFlux(at_faces(self.region, _done(ϕ)), φ)
apply(self, K::Type{Source}, S) = Source(_of_values(_done(S)))
apply(self, K::Type{Production}, ρ, S) = Production(_coefficient(ρ), apply(self, stored, S))
apply(self, K::Type{Production}, S) = Production(apply(self, stored, S))
function apply(self, K::Type{ViscousStress}, μ, U)
    r, μ = self.region, _coefficient(μ)
    μf = at_faces(r, μ)
    Simulate.cell_view!(r, μf, μ)
    ViscousStress(μf, U)
end
apply(self, K::Union{Type{Implicit},Type{Explicit}}, term) = K(term)
_coefficient(x) = (x = _done(x); x isa Union{Number,NamedValue} ? _of_values(_operand(x)) : x)
_flux_of(r, x) = at_faces(r, _coefficient(x))
_diffusion(r, Γ, φ; kw...) = Laplacian(_diffusivity(r, _coefficient(Γ)), φ; kw...)
_diffusivity(r, Γ) = at_faces(r, Γ)
_diffusivity(r, K::AbstractTensorField) = K

# `Time(ρ, φ; from=φ₀)`: the rate of the change of φ since φ₀, ρ(φ - φ₀)/Δt with the weight of the scheme
struct Incremented{T,F}
    term::T
    from::F
end

const Posable = Union{AnyTerm,AnySource}
apply(self, f::Union{typeof(+),typeof(-)}, a::Posable, b::Posable) = f(a, b)
apply(self, f::Union{typeof(+),typeof(-)}, a::AnySource, b) = f(a, Source(_of_values(_done(b))))
apply(self, f::Union{typeof(+),typeof(-)}, a, b::AnySource) = f(Source(_of_values(_done(a))), b)
apply(self, ::typeof(-), a::Posable) = -a
apply(self, f::Union{typeof(+),typeof(-)}, a::Incremented, b::AnyTerm) = Incremented(f(a.term, b), a.from)
apply(self, f::Union{typeof(+),typeof(-)}, a::AnyTerm, b::Incremented) = f === (+) ? Incremented(a + b.term, b.from) : throw(ArgumentError("a rate is added to an equation"))
apply(self, f::Union{typeof(+),typeof(-)}, a::Incremented, b::Incremented) = throw(ArgumentError("an equation takes one Time term"))
apply(self, ::typeof(==), a::AnyTerm, b) = a == _source(b)
apply(self, ::typeof(==), a::Incremented, b) = Incremented(a.term == _source(b), a.from)
_source(s::AnySource) = s
_source(n::Integer) = iszero(n) ? n : Source(_of_values(n))
_source(x) = Source(_of_values(_done(x)))

# terms with sources beside them: `Divergence(ϕ, φ; with=K)`, whose part of the known field K is explicit
struct WithSources{T,S}
    terms::T
    sources::S # on the right-hand side
end
_split(a::WithSources) = a.terms, a.sources
_split(a::AnyTerm) = a, nothing
_add(f, ::Nothing, ::Nothing) = nothing
_add(f, a, ::Nothing) = a
_add(f, ::Nothing, b) = f === (+) ? b : -b
_add(f, a, b) = f(a, b)
const Terms = Union{AnyTerm,WithSources}
apply(self, f::Union{typeof(+),typeof(-)}, a::WithSources, b::Terms) = _joined(f, _split(a), _split(b))
apply(self, f::Union{typeof(+),typeof(-)}, a::AnyTerm, b::WithSources) = _joined(f, _split(a), _split(b))
_joined(f, (t, s), (u, q)) = WithSources(f(t, u), _add(f, s, q))
apply(self, ::typeof(==), a::WithSources, b) = a.terms == (iszero_source(b) ? a.sources : _source(b) + a.sources)
iszero_source(b) = b isa Number && iszero(b)

# what gives the boundary faces of K carried with φ: the conditions of K; for a formula those of its fields, and from the centre of the cell to the foot of
# the normal the gradient that its scheme takes, as for φ, so that a uniform φ + K stays one
_carried_conditions(r, K, x, ϕ, g) = conditions(r, K)
function _carried_conditions(r, K, x::Formula, ϕ, g)
    at_centre = _from_cells(r, x, ϕ)
    isnothing(g) ? at_centre : Formula(+, at_centre, OpenStep(g.K.result, _laws(r, x), mesh(r).faces, mesh(r).boundary_cellsID))
end
_from_cells(r, x, ϕ) = at_faces(r, x)
_from_cells(r, x::Formula, ϕ) = Formula(x.f, map(y -> _from_cells(r, y, ϕ), x.fields))
_from_cells(r, φ::Union{ScalarField,VectorField}, ϕ) = _scheme_at_faces(r, φ, Upwind(), ϕ)
_laws(r, x) = ()
_laws(r, x::Formula) = mapreduce(y -> _laws(r, y), (a, b) -> (a..., b...), x.fields; init=())
_laws(r, φ::Union{ScalarField,VectorField}) = (b = conditions(r, φ); b isa Tuple ? (PatchLaws(b, r.clock),) : ())
# ∇K over the offset of a boundary face, where a field of K takes its value there from the cell
struct OpenStep{G,L,F,C} <: AbstractScalarField
    gradient::G
    laws::L
    faces::F
    cells::C
end
Adapt.@adapt_structure OpenStep
Base.length(s::OpenStep) = length(s.cells)
Fields.value_type(s::OpenStep) = value_type(s.gradient)
Calculate._on_faces(::OpenStep) = true
Calculate.read_ghosts!(mesh, ::OpenStep) = nothing
_visit(v, ::OpenStep) = nothing # made with the gradient of φ, which the values of K read
Base.@propagate_inbounds function Base.getindex(s::OpenStep, f::Integer)
    face = Discretise.BoundaryFace(s.faces, f, s.cells[f], nothing)
    _share(s.laws, face)*reconstruct(s.gradient[face.cell], face.offset)
end
@inline _share(::Tuple{}, face) = zero(face.delta)
@inline _share(laws::Tuple, face) = max(something(Calculate.at_law((bc, r, here) -> Discretise.share(bc, r, here), first(laws), face), zero(face.delta)), _share(Base.tail(laws), face))

function _divergence_with(r, ϕ, φ, K)
    s = schemes_of(r, φ)
    g = isempty(Discretise.requires(s.divergence)) ? nothing : _cached(() -> GradientTogether(φ, K, s, conditions(r, φ); region=r), r, :together, φ, K)
    isnothing(g) || made_by!(() -> grad!(g), r, g.φ.result, φ, K, g.φ.bcs)
    Kf = _cached(r, :carried_with, ϕ, φ, K) do
        FaceView(K, isnothing(g) ? s.divergence : TogetherScheme(s.divergence, g); region=r, bcs=_carried_conditions(r, K, formula_of(r, K), ϕ, g), flux=ϕ)
    end
    made_by!(() -> interpolate!(Kf), r, Kf.result, K, ϕ, Kf.bcs, isnothing(g) ? nothing : g.φ.result)
    isnothing(g) ? Divergence(ϕ, φ) : Divergence(s.divergence, ϕ, φ, g.φ.result), Kf.result
end

# NEW SECTION: an equation solved

# an equation posed on a region: bound once, with every value it reads
struct Posed{E,D,O}
    equation::E
    description::D
    options::O
end
_unknown(d::Model) = first(t.phi for t ∈ d.terms if !(t isa Equations.Marked))
_unknown(d::Incremented) = _unknown(d.term)
_elliptic(d::Model) = all(t -> Equations._kind(t) ∈ (:Laplacian, :FaceFlux), d.terms)
_kinds(d::Model) = map(Equations._kind, d.terms)
_kinds(d::Incremented) = _kinds(d.term)
_same_options(a, b) = a === b
_same_options(a::NamedTuple{N}, b::NamedTuple{N}) where N = all(map(_same_options, a, b))
_same_options(::FieldRelaxation, ::FieldRelaxation) = true
function posed(self, d; kw...)
    r, φ = self.region, _unknown(d)
    p = _cached(() -> Posed(_pose(r, φ, d; kw...), d, values(kw)), r, :posed, φ, _kinds(d))
    isempty(kw) || _same_options(values(kw), p.options) || throw(ArgumentError("the equation of $(something(_name(r, φ), "a field")) was given other options before, $(p.options): an " *
        "equation has the options of its first solve"))
    p.description === d || throw(ArgumentError("the equation of $(something(_name(r, φ), "a field")) was given another coefficient of the same kind: a number that " *
        "changes from step to step is `Δt`, `time` or a value declared with `ScalarSpec`, or is stored in a field"))
    p
end
_same_kind(φ, x) = (x = value_like(x)) isa Number ? φ isa AbstractScalarField : φ isa AbstractVectorField && x isa StaticVector || φ isa AbstractTensorField && x isa StaticMatrix
_pose(r, φ, d::Incremented; kw...) = _pose(r, φ, d.term; old=d.from, rho_old=_time_flux(d.term), increment=true, kw...)
_time_flux(d::Model) = first(t.flux for t ∈ d.terms if Equations._kind(t) === :Time)
function _pose(r, φ, d::Model; increment=false, bounds=nothing, kw...)
    for s ∈ d.sources
        x = source_field(s)
        φ isa StateField || x isa ConstantScalar && iszero(x[1]) || _same_kind(φ, x) || throw(ArgumentError(
            "the source of $(_name(r, φ)) is a $(value_like(x) isa Number ? "scalar" : "vector"), and $(_name(r, φ)) a $(φ isa AbstractScalarField ? "scalar" : "vector")"))
    end
    # a pressure: relaxed after its solve, its non-orthogonal correction with that of what drives the flow beside it
    driving = get(r.cache, (:driving, φ), nothing)
    increment && (d = Model{length(d.terms),length(d.sources)}(map(t -> Equations._kind(t) === :Time ? Time{TimeIntegration.Increment(r.scheme)}(t.flux, t.phi) : t, d.terms), d.sources))
    pressure = φ isa ScalarField && _elliptic(d) && Equations._carries_continuity(r, _name(r, φ)) || increment
    g = !(φ isa Union{ScalarField,VectorField}) ? nothing : isnothing(driving) ? gradient(r, φ; limited=false) : driving.gradient
    options = (; (pressure ? (; relaxation=haskey(kw, :integrator) ? nothing : FieldRelaxation()) : (;))..., (pressure || haskey(kw, :correctors) ? (; grad=g) : (;))...)
    posed = haskey(kw, :integrator) ? d : Model{length(d.terms),length(d.sources)}(map(t -> _kept_coefficient(r, φ, t), d.terms), d.sources)
    e = Equation(posed; region=r, options..., (isnothing(bounds) ? (;) : (; bounds))..., kw...)
    foreach(e -> _keep_current!(r, e, d, posed; explicit=haskey(kw, :integrator)), Equations._equations(e))
    e
end
function _keep_current!(r, e, d, posed=d; explicit)
    foreach(g -> g isa Grad && isnothing(maker(g.result)) && made_by!(g, r, g.result, g.field, g.bcs), e.gradients)
    e.unknown isa Union{ScalarField,VectorField} && !explicit && _predicted!(r, e)
    reads = visit(Reads(r), (map(t -> (t.flux, t.grad, t.type), d.terms), e.eqn.model.sources, e.bcs)).tracks
    kept = Tuple((k.flux, t.flux) for (k, t) ∈ zip(posed.terms, d.terms) if k.flux !== t.flux)
    e.state.prepare = () -> (_current_reads!(r, reads, d.terms); foreach(((k, Γ),) -> k .= Γ, kept))
end
# a coefficient of the faces made from the unknown, kept as the matrix takes it: the flux of the solution is what the matrix balances
function _kept_coefficient(r, φ, t)
    (φ isa StateField || t isa Equations.Marked || Equations._kind(t) ∉ (:Divergence, :Laplacian, :FaceFlux)) && return t
    of = reads(r, φ).tracks
    any(x -> _made_from(x, of), reads(r, t.flux).tracks) ? Operator(like(r, t.flux), t.phi, t.sign, t.type, t.grad) : t
end
_made_from(x::Track, of) = any(o -> o === x, of) || !isnothing(x.maker) && any(i -> _made_from(i, of), x.maker.inputs)
# what the terms read explicitly is made from the unknown, which starts the step on the line through its last values
_predicted!(r, e) = isnothing(e.levels.term) || TimeIntegration.extrapolated!(r.history, e.unknown, (-Inf, Inf))
# what the terms, sources and conditions of an equation read, current: before each assembly, whoever asks for it
function _current_reads!(r, reads, terms)
    current!(reads)
    foreach(t -> read_ghosts!(mesh(r), t.flux), terms)
end

"""
    solve!(equation; force=nothing, reference=nothing, options...)

Solves the equation written, with the settings of its unknown. `force`: a source of the momentum equation that `split_pressure` leaves out, that of the pressure; `reference`: the
value that fixes a pressure no boundary does; `options` those of an [`Equation`](@ref) (`correctors`, `bounds`, `relaxation`, `preconditioner`).
"""
solve!
function apply(self, ::typeof(solve!), d::Union{Model,Incremented}; force=nothing, reference=nothing, kw...)
    r = self.region
    p = posed(self, d; kw...)
    RECORDING[] && return nothing
    if isnothing(force)
        solve!(p.equation; reference)
    else
        solve!(p.equation, Source(refresh_reads!(r, _done(force))); reference)
    end
end
"""
    advance!(equation; integrator=FEuler(), options...)

Advances the unknown of the equation written over the time step with an explicit integrator, by default that of the run, or `FEuler()`. In a `do` block after it: what is stored between
the stages.
"""
advance!
apply(self, ::typeof(advance!), d::Model; kw...) = apply(self, advance!, nothing, d; kw...)
function apply(self, ::typeof(advance!), between, d::Model; integrator=nothing, dt=nothing, kw...)
    r = self.region
    p = posed(self, d; integrator=something(integrator, r.scheme isa AbstractIntegrator ? r.scheme : FEuler()), kw...)
    RECORDING[] && return (isnothing(between) || between(); nothing)
    advance!(p.equation; dt=something(dt, r.clock.dt)) do
        isnothing(between) || (wrote!(p.equation.unknown); between())
    end
    F = get(r.cache, (:advanced_flux, p.equation), nothing)
    isnothing(F) || (F .= p.equation.method.fluxes)
    nothing
end
"""
    relax!(equation; final=false)

Relaxes the unknown of an equation without a rate, a pressure, towards its value before the solve; not in the `final` pass of a time step.
"""
relax!
apply(self, ::typeof(relax!), d::Union{Model,Incremented}; final=false) = (e = posed(self, d).equation; RECORDING[] || relax!(e; final); nothing)
"""
    integrate!(Time(ρ) == S)

`ρ` at the end of the step by the time scheme of the run, from its rate `S` of the present fields.
"""
integrate!
function apply(self, ::typeof(integrate!), d)
    r, ρ = self.region, _unknown(d)
    d.terms isa Tuple{Any} && Equations._kind(only(d.terms)) === :Time || throw(ArgumentError("integrate! takes `Time(ρ) == S`"))
    apply(self, ddt, ρ)
    rate = r.cache[(:ddt, ρ)]
    RECORDING[] && return nothing
    integrate!(rate, refresh_reads!(r, _signed(only(d.sources))))
    wrote!(ρ)
end
_signed(s) = s.sign == 1 ? source_field(s) : Fields._formula(Broadcast.broadcasted(-, source_field(s)))

# the flux of what an equation solved, added to a face field in place as its matrix balances it
struct SolvedFlux{E}
    equation::E
end
struct WithFlux{F,E}
    ϕ::F
    equation::E
end
_varies(::Union{SolvedFlux,WithFlux}) = true
apply(self, ::typeof(+), ϕ, s::SolvedFlux) = WithFlux(_done(ϕ), s.equation)
apply(self, ::typeof(+), s::SolvedFlux, ϕ) = WithFlux(_done(ϕ), s.equation)
apply(self, ::typeof(+), ϕ::SolvedFlux, s::SolvedFlux) = throw(ArgumentError("store the flux of one equation before that of another is added"))
store!(self, φ::FaceScalarField, s::SolvedFlux) = store!(self, φ, WithFlux(uniform(zero(value_type(φ))), s.equation))
function store!(self, φ::FaceScalarField, (; ϕ, equation)::WithFlux)
    φ === ϕ || store!(self, φ, ϕ)
    RECORDING[] && return φ
    equation.state.solved_at == track(equation.unknown).writes || throw(ArgumentError("the flux of the equation of $(equation.name) is that of its solution, and " *
        "$(equation.name) changed since the solve: take `flux(equation)` before"))
    add_flux!(φ, equation)
    wrote!(φ)
    φ
end
function apply(self, ::typeof(flux), d::Union{Model,Incremented})
    e = posed(self, d).equation
    # the array of an explicit step serves other operations after it
    e.method isa Equations.LinearSolve ? SolvedFlux(e) : _cached(() -> zero(e.method.fluxes), self.region, :advanced_flux, e)
end

# NEW SECTION: the velocity in terms of the pressure

"""
    H, r = split_pressure(momentum, ϕ; memory=FullFluxMemory(), consistent=nothing)

The velocity of a solved momentum equation in terms of the pressure, `U = H - r∇p`: `H = (S - Σ a_N U_N)/a_P` of the present velocity, `r = V/a_P`. `ϕ`: the flux of `U`, of which the
faces keep the part of the old time levels in `flux(H)` ([`FluxMemory`](@ref)). `consistent=p`: the larger `r = V/(a_P + Σ a_N)` of SIMPLEC, `H` with the `∇p` it changes by.
"""
function split_pressure end
function apply(self, ::typeof(split_pressure), d::Model, ϕ=nothing; memory=isnothing(ϕ) ? NoFluxMemory() : FullFluxMemory(), consistent=nothing)
    e = posed(self, d).equation
    m = elimination(self.region, e, ϕ; memory, consistent)
    # once for each solve, with the pressure gradient it was solved with
    if !RECORDING[] && track(m.r).writes != e.state.track.writes
        eliminate!(m)
        c = m.consistent
        isnothing(c) || refresh_reads!(self.region, (c.∇p, c.∂p∂n))
        foreach(x -> (track(x).writes = e.state.track.writes; track(x).ghosts = true), (m.r, m.rf))
    end
    m.H, m.r
end
elimination(r, e, ϕ; memory, consistent=nothing) = _cached(r, :elimination, e.unknown, ϕ, memory, consistent) do
    carried = find_term(Divergence, e).flux
    rhof = !isnothing(ϕ) && ϕ === carried ? _density_at_faces(r, e) : nothing
    m = Elimination(e; region=r, flux=something(ϕ, carried), rhof, memory, consistent=isnothing(consistent) ? nothing : _consistent_with(r, consistent))
    r.cache[(:at_faces, m.r)] = m.rf
    checked = isnothing(m.consistent) # H of SIMPLEC keeps the ∇p it was solved with
    made_by!(() -> Equations.eliminated!(m), r, m.H, e.unknown, e; checked)
    ϕH = FaceScalarField(mesh(r))
    r.cache[(:flux_H, m.H)] = made_by!(() -> (Equations.eliminated_flux!(ϕH, m); wrote!(m.H); stamp!(maker(m.H))), r, ϕH, e.unknown, m.rf, e; checked)
    m
end
_density_at_faces(r, e) = (ρ = e.levels.term; isnothing(ρ) || !(ρ.flux isa ScalarField) ? nothing : at_faces(r, ρ.flux))
function _consistent_with(r, p)
    d = get(r.cache, (:driving, p), nothing)
    isnothing(d) || return d.gradient, schemes_of(r, p).laplacian isa Corrected ? corrected(GradientOf(d.gradient.field, d.gradient)) : d.gradient.field
    g = gradient(r, p; limited=false)
    J = two_cells(r, p)
    g, schemes_of(r, p).laplacian isa Corrected ? corrected(GradientOf(J, g)) : J
end
