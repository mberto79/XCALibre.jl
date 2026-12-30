export Equation

# mutable: passed by reference, like Bound (inline copies slow native compilation)
"""
    Equation{U,...}

A bound equation: its terms with their schemes, the boundary conditions and solver settings of
its unknown, matrix storage, preconditioner and linear-solver workspace. Made by binding a
description, `Time(rho, k) + Divergence(mdotf, k) - Laplacian(μk, k) + Si(Dk, k) == Source(Pk)`,
and solved with `solve!`.
"""
mutable struct Equation{U,E,S,CP,G,T,B,M,CL,N,F} <: AbstractBoundEquation
    const name::Symbol
    const unknown::U
    const eqn::E          # ModelEquation: its bound terms and sources, and the storage assembled in place
    const method::S       # what solves it: a LinearSolve, or the Stepper of an explicit integrator
    const couplings::CP   # its terms on other unknowns
    const bcs # untyped, as Configuration.boundaries
    const gradients::G    # gradients its terms read, refreshed before each assembly
    const levels::T       # OldLevels
    const bounds::B       # what keeps the unknown admissible after each solve, a tuple in order
    const mesh::M
    const clock::CL
    const state::EquationState{N,F}
end
nonvalue(@nospecialize(T::Type{<:Equation})) = true
mesh(e::Equation) = e.mesh
owned(e::Equation, x) = owned(mesh(e), x)

# the matrix solve of an equation: its solver and settings, its relaxation, and its passes for the non-orthogonal
# correction, each with the gradient `grad` of the solution so far
struct LinearSolve{D,S,R,G,C,F,Y}
    seam::D         # the ModelEquation (serial) or its DistributedEqn (distributed mesh)
    setup::S        # SolverSetup
    relaxation::R
    correctors::Int
    grad::G         # gradient of a pressure equation
    correction::C   # face store of the non-orthogonal correction (`nothing` when not corrected)
    sources::F      # the explicit fluxes of its terms at the faces while it is assembled (`nothing` without)
    reference::Y    # copy of the unknown before each pass, read where a condition lags its value (`nothing` without)
    fixed # the conditions of the velocity, which fix the flux of a pressure equation; untyped, as Configuration.boundaries
end

# the Time term (or `nothing`), the levels of the unknown it reads and those of its coefficient
struct OldLevels{T,O,R}
    term::T
    old::O
    coefficient::R
end

Base.getproperty(e::Equation, s::Symbol) = s === :stats ? getfield(e, :state).stats : getfield(e, s)

"""
    Equation(description; region, kwargs...)
    Equation(description; name, region, bcs, schemes, solver, kwargs...)

Binds an equation description. Without `name` the unknown is found among the fields of `region` and its
name gives the schemes, boundary conditions, solver settings and declared bounds, and the scalar equations
of the region share one matrix storage. Each term without a scheme takes the one of `schemes` (the
`Schemes` of the unknown). The cell gradient of the unknown that its terms read (a convection scheme that
requires it, a `Corrected()` Laplacian, a `ViscousStress`) is `grad` when given, else the one of `bindings` (same field,
gradient scheme and limiter); a limiter acts on that of the convection scheme alone. The equation refreshes it before each assembly.

Every term acts on the unknown, but those marked `Implicit(term)` or `Explicit(term)` may act on another scalar field of
the region (or of `bindings`), whose boundary conditions and schemes they take. In a region the rate and the convection carry one
quantity: `Time(rho, φ)` with the mass flux `mdotf`, or `Time(φ)` with the volume flux `phif`; a mix is an error.

# Keywords

- `name`: name of the unknown, used in messages and `show`.
- `mesh`, `bcs`, `schemes`, `solver` (`SolverSetup`): the mesh, the boundary conditions, schemes and
  solver settings of the unknown.
- `time`: the time scheme of its Time term, the region's; `SteadyState()` outside a region.
- `relaxation`: `DiagonalDominance()` (default), `MatrixRelaxation()`, `FieldRelaxation()` or `nothing` (no relaxation).
- `correctors`, `grad`: non-orthogonal correction passes of a pressure equation and the bound
  gradient its terms read, refreshed before each pass: of the unknown, or a least-squares `Grad` of a
  `FaceJump` balanced with it (p_rgh with gravity); with `grad` a `Corrected()` Laplacian keeps its
  correction per face (`correction`) for the flux correction of a pressure–velocity coupling.
- `velocity`: that whose flux a pressure equation completes (`add_flux!`), a field of the region or its conditions: where they fix it the flux stays. The
  pressure of a flow has its `U`.
- `storage`: `nothing` (new storage), `Own()`, or an equation whose matrix storage is shared.
- `preconditioner`: an equation whose preconditioner is shared, or `Own()` for one kept while other equations are solved.
- `bindings`: the `Bindings` of the solver, whose bound gradient of the unknown the terms use
  instead of making their own.
- `old`, `rho_old`: an Euler Time term that reads these fields as the old level of the unknown and of its
  coefficient instead of the levels the region keeps; outside a region the default is the unknown and the
  coefficient as they are at assembly.
- `bounds`: what keeps the unknown admissible, one or a tuple applied in order after each solve: `NeighbourAverage()`,
  a clamp `(min, max)` (of a state, by the name of its quantities), or `FluxCorrected(bounds)` of an explicit transport.
- `region`: the region of a simulation: the equation takes its mesh and clock, reads the cell views
  declared on it and is logged by the run. Outside a simulation give `mesh` (and `clock`, default
  a clock at time zero with unit time step).
- `petsc_options`: extra PETSc options on a distributed mesh.
- `integrator`: an explicit integrator (`FEuler()`, `RK2()`, `SSPRK3()`, ...): the equation has no matrix and takes no
  `solver`, and is advanced with `advance!`. Needs a Time term.
"""
function Equation(model::Model; name=nothing, region=nothing, kwargs...)
    isnothing(name) || return _equation(model; name, region, kwargs...)
    _equation(model; merge(_from_region(region, _unknown(model, :equation), model.terms), values(kwargs))...)
end

# the settings of an unknown found by its name in the region: its schemes, boundary conditions, solver and declared
# bounds, the matrix storage the region's scalar equations share
# and the gradients bound on the region
function _from_region(r::Region, phi, terms)
    field = findfirst(f -> f === phi, r.fields)
    isnothing(field) && throw(ArgumentError(
        "Equation: its unknown is none of the region's fields ($(join(keys(r.fields), ", "))); give `name`, `bcs`, `schemes` and `solver`"))
    n = r.numerics
    spec = get(r.register.declared, field, nothing)
    (; name=case_name(n.solvers, field), region=r, bcs=n.boundaries[field], schemes=field_schemes(r, field), solver=get(n.solvers, field, nothing),
        bounds=isnothing(spec) ? () : spec.bounds, storage=_shared(r, phi), bindings=Bindings(r),
        velocity=_carries_continuity(r, field) ? r.fields.U : nothing)
end
# the schemes of a field: what its entry in the case gives, then the default of the algorithm or model that solves it, then the `default` of the case
field_schemes(r, field) = _field_schemes(r, field, nothing)
function _field_schemes(r, field, missing_entry)
    s, default = hasproperty(r.numerics, :schemes) ? r.numerics.schemes : (;), get(r.default_schemes, field, nothing)
    isnothing(default) || haskey(s, case_name(s, field)) || return default
    filled(isnothing(missing_entry) ? s[field] : get(s, field, missing_entry), default)
end
# the pressure of a flow, whose equation completes the flux of `U`
_carries_continuity(r, field) = haskey(r.fields, :U) && :continuity ∈ source_keys(r.models, field)
# a state is `W` of the case: the conditions its fluxes read, and a solve with `solvers.W` unless the time scheme is explicit
function _from_region(r::Region, ::StateField, terms)
    (; boundaries, solvers) = r.numerics
    names = Tuple(union((conditions(t.flux) for t ∈ terms if t.flux isa StateFlux)...))
    how = r.scheme isa AbstractIntegrator ? (; integrator=r.scheme) : (; solver=get(solvers, :W, nothing))
    (; name=:W, region=r, bcs=NamedTuple{names}(boundaries), schemes=nothing, how...)
end
_from_region(::Nothing, phi, terms) = throw(ArgumentError(
    "Equation: give `name`, `bcs`, `schemes` and `solver`, or `region` to take them from the name of its unknown"))
_shared(r, phi) = nothing
_has_matrix(e) = e isa Equation && e.method isa LinearSolve
function _shared(r, phi::AbstractScalarField)
    i = findfirst(e -> _has_matrix(e) && e.unknown isa AbstractScalarField, r.equations)
    isnothing(i) ? nothing : r.equations[i]
end

function _equation(model::Model; name::Symbol, region=nothing, mesh=region_mesh(region), bcs, schemes,
        solver=nothing, integrator::Union{Nothing,AbstractIntegrator}=nothing, time=_time_scheme(region),
        relaxation::RelaxationMode=isnothing(integrator) ? DiagonalDominance() : nothing, correctors::Integer=0, grad=nothing, velocity=nothing,
        storage=nothing, preconditioner=nothing, bindings=nothing, old=nothing, rho_old=nothing,
        bounds=(), clock=region_clock(region, mesh),
        petsc_options=PETSC_OPTIONS[])
    unknown = _unknown(model, name)
    unknown isa AbstractTensorField && return _component_equations(model, unknown; name, region, mesh, bcs, schemes, solver, integrator, time,
        relaxation, storage, preconditioner, bindings, bounds, clock, petsc_options)
    model = _rate_positive(model, unknown)
    own, others = _split_terms(model.terms, unknown)
    bcs = _conditions(bcs, unknown, mesh, name)
    check_cell_sources(bcs, model.sources, mesh, name)
    _check_integration(integrator, solver, name, bcs, relaxation, correctors)
    bounds = _bind_bounds(bounds, unknown, integrator, name)
    unknown isa StateField && !all(t -> _kind(t) === :Time || t.flux isa StateFlux, model.terms) && throw(ArgumentError(
        "equation $name: a state takes `Time(W)` and `Divergence(F, W)` of its fluxes (`InviscidFlux`, `ViscousFlux` or a `StateFlux` of your own)"))
    correctors > 0 && any(t -> _orthogonal(t, schemes), own) && throw(ArgumentError(
        "equation $name: correctors = $correctors (the solver's ncorrectors) needs a Laplacian scheme with " *
        "the non-orthogonal correction; the Laplacian scheme of $name is Orthogonal(): use Corrected() or ncorrectors = 0"))
    common = (; region, mesh, clock)
    _stress_term(name, own...)
    _check_carrier(name, region, own)
    # a Corrected() Laplacian of an equation with its bound gradient (pressure) keeps its correction per face
    correction = !isnothing(grad) && any(t -> _diffusion(t, schemes) isa Corrected, own) ?
        FaceScalarField(mesh) : nothing
    symmetric = all(_symmetric, own)
    !isnothing(solver) && solver.solver isa Cg && !symmetric && is_report_rank(mesh) && @warn "The matrix of $name is not symmetric, " *
        "for which Cg() may diverge: give `solvers.$name` no `solver`, or Bicgstab()"
    any(t -> _kind(t) === :Time && t.flux isa Stored, own) && !(isnothing(integrator) && unknown isa AbstractScalarField &&
        implicit_scheme(time) isa Union{SteadyState,Euler,BDF2}) && throw(ArgumentError("equation $name: `Time(f, $name)` is of a scalar, and " *
        "takes a scheme that differences old values, Euler() or BDF2()"))
    own, coefficients = _face_coefficients(own, bindings, common)
    solver = bound_setup(solver, float_type(mesh); symmetric, elliptic=all(t -> _kind(t) ∈ (:Laplacian, :FaceFlux) || _kind(t) === :Time && time isa SteadyState, own))
    (; ∇φ, raw) = ∇s = _unknown_gradients(own, unknown, grad, schemes, common, bcs, bindings)
    N = _solved(unknown, mesh)
    terms = map(t -> _bind_term(t, schemes, (; common..., time, ∇φ, raw, correction, solved=N)), own)
    couplings = _couplings(others, unknown, name, bindings, region, mesh, clock, time)
    time_term = _time_term(name, terms...)
    _check_correctors(name, correctors, grad, terms)
    gradients = (coefficients..., _made(∇s)...)
    sources = (map(s -> _bind_source(s, unknown, mesh, name), model.sources)..., bind_sources(region, name, unknown, N)...)
    bound = Model{length(terms),length(sources)}(terms, sources)
    eqn, seam = _system(integrator, bound, unknown, mesh, bcs, region; name, solver, storage, preconditioner, petsc_options)
    F = float_type(mesh)
    state = EquationState{N,F}(ntuple(_ -> SolveStats{F}(), N), region !== nothing,
        NTuple{N,SolveStats{F}}[], NaN, Track(), -1, () -> nothing)
    method = isnothing(integrator) ? LinearSolve(seam, solver, _bind_relaxation(relaxation, unknown), Int(correctors), grad, correction, _source_values(terms, unknown, region, mesh),
            _reference(bcs, unknown, mesh), _flux_conditions(velocity, region)) : stepper(integrator, bounds, terms, unknown, region, mesh)
    levels = OldLevels(time_term, (isnothing(integrator) ? _old_levels(time_term, region, name, old, rho_old) :
        ((), _start_density(time_term, region, name, rho_old)))...)
    e = Equation(name, unknown, eqn, method, couplings, bcs, gradients, levels, bounds, mesh, clock, state)
    register!(region, e)
    e
end

# face values to share where the faces of the terms have an explicit flux of some work
_source_values(terms, φ, region, mesh) = any(makes_face_source, terms) ? face_work(region, φ, mesh) : nothing
_flux_conditions(::Nothing, region) = ()
_flux_conditions(bcs::Tuple, region) = bcs
_flux_conditions(U::AbstractField, region) = region_boundaries(region)[registered_name(region, U)]

# solved components, or quantities of a state
_solved(::AbstractScalarField, mesh) = 1
_solved(::AbstractVectorField, mesh) = n_components(mesh)
_solved(W::StateField, mesh) = length(W.fields)

# a state takes the conditions of the fields its terms read, by name, together on each patch
_conditions(bcs, ::StateField, mesh, name) = throw(ArgumentError(
    "equation $name: the conditions of a state are those of the fields its terms read, by name: `bcs=(; U=..., p=...)`"))
_conditions(bcs, φ, mesh, name) = specialise(bcs, φ, mesh, name)
function _conditions(bcs::NamedTuple, ::StateField, mesh, name)
    foreach(k -> foreach(bc -> check_bound(bc, mesh, k), bcs[k]), keys(bcs))
    map((c...) -> NamedTuple{keys(bcs)}(c), map(unconnected, values(bcs))...)
end

# the bounds as a tuple; those of a state are clamps of its quantities, by name
_bind_bounds(::Union{Nothing,Tuple{}}, φ, integrator, name) = ()
_bind_bounds(b, φ, integrator, name) = _bind_bounds((b,), φ, integrator, name)
_bind_bounds(b::Tuple{Any,Any}, φ, integrator, name) = all(x -> x isa Union{Real,Formula}, b) ? (b,) : _check_bounds(b, φ, integrator, name)
_bind_bounds(b::Tuple, φ, integrator, name) = _check_bounds(b, φ, integrator, name)
function _check_bounds(bounds, φ::AbstractScalarField, integrator, name)
    ok(b) = b isa Union{NeighbourAverage,Tuple{Any,Any}} || b isa FluxCorrected && integrator isa FEuler
    all(ok, bounds) || throw(ArgumentError("equation $name: `bounds` are `NeighbourAverage()`, a clamp `(lo, hi)` and, with " *
        "`integrator=FEuler()`, `FluxCorrected(...)`; got $bounds"))
    bounds
end
_check_bounds(bounds, φ, integrator, name) = throw(ArgumentError("equation $name: `bounds` are of a scalar unknown or a state"))
_bind_bounds(::Union{Nothing,Tuple{}}, ::StateField, integrator, name) = ()
_bind_bounds(b, W::StateField, integrator, name) = _no_state_bounds(b, W, name)
_bind_bounds(b::Tuple{Any,Any}, W::StateField, integrator, name) = _no_state_bounds(b, W, name)
_bind_bounds(b::Tuple, W::StateField, integrator, name) = _no_state_bounds(b, W, name)
_no_state_bounds(b, W, name) = throw(ArgumentError(
    "equation $name: `bounds` of a state give (lo, hi) by quantity ($(join(keys(W.fields), ", "))), got $b"))
function _bind_bounds(b::NamedTuple, W::StateField, integrator, name)
    keys(b) ⊆ keys(W.fields) || _no_state_bounds(b, W, name)
    (map(k -> get(b, k, nothing), keys(W.fields)),)
end

# the matrix, linear solver and preconditioner of an implicit equation, and what it solves through (itself, or PETSc on
# a distributed mesh); an explicit one has none
function _system(::Nothing, bound, unknown, mesh, bcs, region; name, solver, storage, preconditioner, petsc_options)
    eqn = ModelEquation(_model_kind(unknown), bound, _storage(storage, unknown, mesh, bcs, region), (), ())
    linear_solver(value_type(mesh), eqn, mesh, solver, preconditioner, unknown, region; petsc_options, label=String(name))
end
# `eqn` with its solver and preconditioner, and what it solves through; a number type that carries derivatives has a
# method of its own (ForwardDiff extension)
function linear_solver(::Type, eqn, mesh, solver, preconditioner, unknown, region; kw...)
    eqn = _with_solver(mesh, eqn, solver, preconditioner, unknown, region; kw...)
    eqn, wrap_eqn(eqn, mesh, solver; kw...)
end
# a scalar system for φ on the pattern of `eqn`, with a matrix and a right-hand side of its own in the number type of
# `mesh`, and what it solves through
function similar_system(eqn, φ, mesh, solver; petsc_options="", label="")
    (; A, diag_nz, face_nz) = eqn.equation
    pattern = Sparsity(with_values(A, zeros_like(_nzval(A), length(_nzval(A)), value_type(mesh))), diag_nz, face_nz)
    model = Model{1,0}((Si(ConstantScalar(one(value_type(mesh))), φ),), ())
    system = ModelEquation(_model_kind(φ), model, ScalarEquation(pattern, residual_scratch(mesh)), (), ())
    linear_solver(value_type(mesh), system, mesh, solver, nothing, φ, nothing; petsc_options, label)
end
_system(::AbstractIntegrator, bound, unknown, mesh, bcs, region; kw...) =
    (ModelEquation(nothing, bound, nothing, (), ()), nothing)

function _check_integration(::Nothing, solver, name, args...)
    isnothing(solver) && throw(ArgumentError("equation $name has no solver settings: give `solvers.$name` in " *
        "`Configuration`, `solver=` at the call, or an explicit `integrator=`"))
    nothing
end
function _check_integration(integrator, solver, name, bcs, relaxation, correctors)
    isnothing(relaxation) && correctors == 0 || throw(ArgumentError(
        "equation $name: an explicit integrator takes no `relaxation` or `correctors`"))
    i = findfirst(has_cell_constraint, bcs)
    isnothing(i) || throw(ArgumentError("equation $name: $(nameof(typeof(bcs[i]))) fixes the values of its wall cells in the " *
        "matrix; solve the equation implicitly (no `integrator`)"))
    nothing
end

# the state of the linear solver it solves through (the seam's: PETSc's on a distributed mesh)
checkpoint_state(e::Equation{<:StateField}) = nothing
checkpoint_state(e::Equation) = _has_matrix(e) ? (; solver=checkpoint_state(e.method.seam.solver)) : nothing
restore_state!(e::Equation, data::NamedTuple) = (e.state.prepared = NaN; restore_state!(e.method.seam.solver, data.solver))

# an explicit equation reads its unknown itself and the density at the start of the step
function _start_density(term, region, name, rho_old)
    isnothing(term) && throw(ArgumentError("equation $name: an explicit integrator needs a Time term"))
    kept = !isnothing(region) && !(Discretise.ddt_scheme(term.type) isa SteadyState)
    (something(rho_old, kept ? Simulate.old(region, term.flux) : term.flux),)
end

# the old levels the Time term reads, from the region's store (one per previous level of its scheme), and of its
# coefficient; under a scheme that keeps a rate, the source the driver makes of them and the rate. Outside a region
# (or `old` given, Euler only) the one level given: by default the unknown and the coefficient as they are.
function _old_levels(term, region, name, old, rho_old)
    isnothing(term) && return ((), ())
    s = Discretise.ddt_scheme(term.type)
    N = previous_levels(s)
    N == 0 && return ((), ())
    if isnothing(region) || !isnothing(old)
        N == 1 && !keeps_rate(s) || throw(ArgumentError("equation $name: a $(_scheme_string(term.type)) Time term " *
            "keeps its old levels in the driver of a region: bind it with `region=` and no `old`"))
        return ((something(old, term.phi),), (something(rho_old, term.flux),))
    end
    levels = (ntuple(k -> Simulate.old(region, term.phi, k), N), ntuple(k -> Simulate.old(region, term.flux, k), N))
    integrated!(region.history, term.phi, term.flux)
    keeps_rate(s) || return levels
    source = zero(term.phi)
    keep_rate!(region, Symbol(name, :_ddt0), term.phi, term.flux, zero(term.phi), source)
    (source, ())
end

# a region made without `Configuration` numerics (a model test) runs steady
_time_scheme(r::Region) = implicit_scheme(r.scheme)
_time_scheme(::Nothing) = SteadyState()

const Marked = Operator{<:Any,<:Any,<:Any,<:Union{Coupled,Deferred}}

# the unknown is the field of every term without a mark
function _unknown(model, name)
    own = findfirst(t -> !(t isa Marked), model.terms)
    isnothing(own) && !all(t -> t.phi === model.terms[1].phi, model.terms) && throw(ArgumentError(
        "equation $name: every term is marked and they act on different fields; the unknown is the field of a term without a mark"))
    phi = model.terms[something(own, 1)].phi
    for t ∈ model.terms
        t.phi === phi || t isa Marked || throw(ArgumentError(
            "equation $name: every term must act on the same unknown; a $(_kind(t)) term acts on another field: mark it, " *
            "`Implicit(term)` (implicit in a `System`) or `Explicit(term)`"))
        _check_source_coefficient(name, t)
    end
    phi
end

# `-Time(φ) + ... == S` is the equation with every sign turned: sources of the case and explicit schemes add to the rate of the unknown
_rate_positive(model::Model{TN,SN}, φ) where {TN,SN} = any(t -> _kind(t) === :Time && t.phi === φ && t.sign < 0, model.terms) ?
    Model{TN,SN}(map(ModelFramework._flip, model.terms), map(ModelFramework._flip, model.sources)) : model
# the terms on the unknown and the marked ones on other fields; `Implicit` is what an own term is anyway
_split_terms(::Tuple{}, phi) = ((), ())
function _split_terms(terms::Tuple, phi)
    t = first(terms)
    own, others = _split_terms(Base.tail(terms), phi)
    t.phi === phi || return own, (t, others...)
    (t isa Operator{<:Any,<:Any,<:Any,<:Coupled} ? unmarked(t) : t, own...), others
end

# a vector or matrix coefficient of Si needs a vector unknown (one coefficient per component)
_check_source_coefficient(name, t) = nothing
_check_source_coefficient(name, t::Marked) = _check_source_coefficient(name, unmarked(t))
_check_source_coefficient(name, ::Operator{<:Union{AbstractVectorField,AbstractTensorField},<:AbstractScalarField,<:Any,Si}) =
    throw(ArgumentError("equation $name: Si takes a vector or matrix coefficient only on a vector unknown"))

_kind(t::Operator) = _kind(t.type)
_kind(::Unbound{K}) where K = nameof(K)
_kind(::Time) = :Time
_kind(::Laplacian) = :Laplacian
_kind(::Divergence) = :Divergence
_kind(::Si) = :Si
_kind(x::Union{Coupled,Deferred}) = _kind(x.kind)
_kind(x) = nameof(typeof(x))

# the bound term; `b` holds the common keywords, the cell gradient ∇φ of the unknown, that without its limiter, `raw`, and the face store of a correction
_bind_term(t::Operator, schemes, b) = @set t.flux = _flux(t.flux, b)
_bind_term(t::Operator{<:Any,<:Any,<:Any,<:Deferred}, schemes, b) = _mark(Deferred, _bind_term(unmarked(t), schemes, b))
_bind_term(t::Operator{<:Union{AbstractVectorField,AbstractTensorField,Formula},<:AbstractVectorField,<:Any,Si}, schemes, b) =
    Operator(SolvedPart{b.solved}(_flux(t.flux, b)), t.phi, t.sign, t.type)
function _bind_term(t::Operator{<:Any,<:Any,<:Any,<:Unbound}, schemes, b)
    op = _lower(t.type, _flux(t.flux, b), t.phi, schemes, b)
    @set op.sign = t.sign
end

_flux(f, (; mesh)) = in_precision(float_type(mesh), f)
_flux(::One, (; mesh)) = ConstantScalar(one(_get_int(mesh)))
_flux(Γ::NamedTuple, b) = map(x -> _flux(x, b), Γ)

# diffusion coefficients given in the cells as views of their face values, and those views, refreshed before each assembly
function _face_coefficients(terms, bindings, common)
    views = AbstractField[]
    terms = map(t -> _kind(t) ∈ (:Laplacian, :ViscousStress, :ElasticStress) ? (@set t.flux = _at_faces!(views, t.flux, bindings, common)) : t, terms)
    terms, Tuple(views)
end
_at_faces!(views, Γ::NamedTuple, bindings, common) = map(x -> _at_faces!(views, x, bindings, common), Γ)
function _at_faces!(views, Γ, bindings, common)
    _in_cells(Γ) || return Γ
    append!(views, _field_views(Γ, bindings, common))
    push!(views, FaceView(Γ; common..., bcs=_at_patches(Γ, views)))
    last(views)
end
_in_cells(Γ) = Γ isa ScalarField
_in_cells(p::Formula) = any(φ -> φ isa Union{ScalarField,VectorField,TensorField,SymmetricTensorField} || _in_cells(φ), p.fields)
# the face values of the fields of an expression that have conditions, from which it takes its boundary values
_field_views(Γ, bindings, common) = ()
function _field_views(p::Formula, bindings, common)
    known(φ) = !isnothing(bindings) && (n = _field_name(bindings, φ); !isnothing(n) && haskey(bindings.boundaries, n))
    all(φ -> φ isa ConstantScalar || known(φ), p.fields) || return ()
    [FaceView(φ; common..., bcs=bindings.boundaries[_name(bindings, φ)]) for φ ∈ unique(objectid, collect(Any, p.fields)) if known(φ)]
end
_at_patches(Γ, views) = nothing # those of the cells
function _at_patches(p::Formula, views)
    at(φ) = φ isa ConstantScalar ? φ : (i = findfirst(v -> v.field === φ, views); isnothing(i) ? nothing : views[i].result)
    faces = map(at, p.fields)
    any(isnothing, faces) ? nothing : Formula(p.f, faces)
end

in_precision(T, s::Source) = @set s.field = in_precision(T, s.field)
_bind_source(s, φ, mesh, name) = in_precision(float_type(mesh), s)
_bind_source(s, W::StateField, mesh, name) = _state_source(in_precision(float_type(mesh), s), W, name)

# `t` bound as an equation on `region` binds it, ∇φ the cell gradient of its unknown: for a model that evaluates the
# face fluxes of a term of another model's equation (the work of the momentum stress)
bind_term(t::Operator, schemes, region, ∇φ) = _bind_term(t, schemes, (; region, mesh=region_mesh(region),
    clock=region.clock, time=_time_scheme(region), ∇φ, raw=∇φ, correction=nothing, solved=_solved(t.phi, region_mesh(region))))

_lower(::Unbound{Time}, flux, phi, schemes, b) = Time{b.time}(flux, phi)
function _lower(u::Unbound{Laplacian}, flux, phi, schemes, b)
    s = something(u.scheme, schemes.laplacian)
    Operator(flux, phi, 1, Laplacian{Linear}(), _nonorthogonal(s, b.raw, b.correction))
end
# a tensor coefficient: the normal diffusivity in the matrix, the cross diffusion explicit
function _lower(u::Unbound{Laplacian}, K::AbstractTensorField, phi, schemes, b)
    s = something(u.scheme, schemes.laplacian)
    Operator(NormalDiffusivity(K, face_normals(K)), phi, 1, Laplacian{Linear}(),
        (_nonorthogonal(s, b.raw, b.correction)..., CrossDiffusion(K, b.raw)))
end
_lower(u::Unbound{Divergence}, F::StateFlux, W, schemes, b) = (s = something(u.scheme, Upwind()); check_scheme(s); Operator(F, W, 1, Divergence(s)))
function _lower(u::Unbound{Divergence}, flux, phi, schemes, b)
    s = something(u.scheme, schemes.divergence)
    isempty(requires(s)) ? Divergence(s, flux, phi) : Divergence(s, flux, phi, b.∇φ)
end
# the implicit Laplacian on μ with the explicit rest ∇·(μ dev2(∇Uᵀ)) and the non-orthogonal correction as face fluxes
function _lower(u::Unbound{ViscousStress}, flux, phi, schemes, b)
    stress = (TransposeStress(b.raw, something(u.scheme.cell, declared_view(b.region, flux), Some(nothing))),)
    Operator(flux, phi, 1, Laplacian{Linear}(), (_nonorthogonal(schemes.laplacian, b.raw, nothing)..., stress...))
end

# the implicit Laplacian on 2μ + λ with the rest of the stress as a face flux
function _lower(::Unbound{ElasticStress}, (; λ, μ), phi, schemes, b)
    b.raw isa Grad{<:Fitted} || !any(leaves_value, b.raw.bcs) || throw(ArgumentError("ElasticStress: a Traction condition leaves the " *
        "displacement of its patch open, which needs `Schemes(gradient=LeastSquares())` or `LsqMidpoint()`"))
    Operator(Formula((λ, μ) -> 2μ + λ, λ, μ), phi, 1, Laplacian{Linear}(), (_nonorthogonal(schemes.laplacian, b.raw, nothing)..., ElasticRest(b.raw, λ, μ)))
end

_nonorthogonal(::Orthogonal, ∇φ, store) = ()
_nonorthogonal(::Corrected, ∇φ, store) = (NonOrthogonal(∇φ, store),)

_diffusion(t::Operator{<:Any,<:Any,<:Any,<:Unbound{Laplacian}}, schemes) = something(t.type.scheme, schemes.laplacian)
const UnboundStress = Union{Unbound{ViscousStress},Unbound{ElasticStress}}
_diffusion(t::Operator{<:Any,<:Any,<:Any,<:UnboundStress}, schemes) = schemes.laplacian
_diffusion(t::Marked, schemes) = _diffusion(unmarked(t), schemes)
_diffusion(t, schemes) = nothing
_orthogonal(t, schemes) = _diffusion(t, schemes) isa Orthogonal

_reads_gradient(t::Operator{<:StateFlux,<:Any,<:Any,<:Unbound{Divergence}}, schemes) = false # it holds what it reads
_reads_gradient(t::Operator{<:Any,<:Any,<:Any,<:Unbound{Divergence}}, schemes) =
    !isempty(requires(something(t.type.scheme, schemes.divergence)))
_reads_gradient(t::Operator{<:Any,<:Any,<:Any,<:UnboundStress}, schemes) = true
_reads_gradient(t::Operator{<:AbstractTensorField,<:Any,<:Any,<:Unbound{Laplacian}}, schemes) = true
_reads_gradient(t::Marked, schemes) = _reads_gradient(unmarked(t), schemes)
_reads_gradient(t, schemes) = _diffusion(t, schemes) isa Corrected

# the cell gradients of the unknown that its terms read, ∇φ of a convection scheme and `raw`, without the limiter, of the others: the equation's `grad`,
# those of `bindings` or its own
function _unknown_gradients(terms, φ, given, schemes, common, bcs, bindings)
    reading = filter(t -> _reads_gradient(t, schemes), terms)
    isempty(reading) && return (∇φ=nothing, raw=nothing)
    named = !isnothing(bindings) && !isnothing(_field_name(bindings, φ))
    make(raw; limited) = named ? bind!(bindings, grad(φ; limited)) :
        Grad(φ; common..., scheme=schemes.gradient, limiter=limited ? schemes.limiter : NoLimiter(), bcs, raw)
    limited(t) = _kind(unmarked(t)) === :Divergence
    one = schemes.limiter isa NoLimiter || !any(limited, reading)
    isnothing(given) || given.limiter isa NoLimiter || throw(ArgumentError(
        "`grad` corrects the diffusion of an equation, which takes the gradient without a limiter: give `Grad(φ; bcs, ...)` with none"))
    raw = !isnothing(given) ? given : one || !all(limited, reading) ? make(nothing; limited=false) : nothing
    (; ∇φ=one ? raw : make(raw; limited=true), raw)
end
_made((; ∇φ, raw)) = (raw = something(raw, isnothing(∇φ) ? nothing : ∇φ.raw, Some(nothing)); filter(!isnothing, raw === ∇φ ? (raw,) : (∇φ, raw)))

_is_stress(::Operator{<:Any,<:Any,<:Any,<:UnboundStress}) = true
_is_stress(t::Marked) = _is_stress(unmarked(t))
_is_stress(_) = false
_stress_term(name) = nothing
function _stress_term(name, t, rest...)
    _is_stress(t) || return _stress_term(name, rest...)
    any(_is_stress, rest) && throw(ArgumentError("equation $name has more than one stress term"))
    t
end

# a quantity per unit mass is carried by the mass flux, one per unit volume by the volume flux
_check_carrier(name, ::Nothing, terms) = nothing
function _check_carrier(name, region, terms)
    rho, density = [t.flux for t ∈ terms if _kind(t) === :Time], lookup(region, :rho)
    length(rho) == 1 || return nothing
    refuse(time, flux, right) = throw(ArgumentError("equation $name: `$time` with a $flux flux: the rate and the convection carry " *
        "different quantities; write `$right`"))
    for t ∈ terms
        units = _kind(t) === :Divergence && t.flux isa AbstractField ? field_units(region, t.flux) : nothing
        units == SI.volume_flux && !isnothing(density) && only(rho) === density &&
            refuse("Time(rho, $name)", "volume", "Time(rho, $name) + Divergence(mdotf, $name)")
        units == SI.mass_flux && only(rho) isa One && refuse("Time($name)", "mass", "Time(rho, $name) + Divergence(mdotf, $name)")
    end
end

find_term(::Type{K}, e::Equation) where K = find_term(K, e.eqn.model.terms)

_is_time(::Operator{<:Any,<:Any,<:Any,<:Time}) = true
_is_time(_) = false
# a term whose matrix is symmetric, so that an equation of them alone takes a conjugate-gradient solver
_symmetric(t) = _kind(t) ∈ (:Time, :Laplacian, :ViscousStress, :ElasticStress, :Si, :FaceFlux)

_time_term(name) = nothing
function _time_term(name, t, rest...)
    _is_time(t) || return _time_term(name, rest...)
    any(_is_time, rest) && throw(ArgumentError("equation $name has more than one Time term"))
    t
end

function _check_correctors(name, correctors, grad, terms)
    correctors ≥ 0 || throw(ArgumentError("equation $name: correctors must be ≥ 0, got $correctors"))
    correctors == 0 && return nothing
    isnothing(grad) && throw(ArgumentError("equation $name: correctors = $correctors needs the bound gradient of $name (grad=)"))
    isnothing(find_term(Laplacian, terms)) && throw(ArgumentError("equation $name: correctors = $correctors needs a Laplacian term"))
    nothing
end

_storage(::Union{Nothing,Own}, phi, mesh, bcs, region) = _new_storage(phi, _system_parts(region, mesh)..., mesh)
_new_storage(::AbstractScalarField, pattern, scratch, mesh) = ScalarEquation(pattern, scratch)
_new_storage(::AbstractVectorField, pattern, scratch, mesh) = VectorEquation(pattern, scratch, mesh)
_storage(e::Equation, phi, mesh, bcs, region) = _storage(e.eqn, phi, mesh, bcs, region)
_storage(e::ModelEquation, phi, mesh, bcs, region) = e.equation
_storage(e::AbstractEquation, phi, mesh, bcs, region) = e

# the sparsity pattern and residual scratch of a new matrix storage: those of the region's equations on its mesh
_system_parts(::Nothing, mesh) = (Sparsity(mesh), residual_scratch(mesh))
function _system_parts(r::Region, mesh)
    eqs = [e.eqn.equation for e ∈ r.equations if _has_matrix(e)]
    (isempty(eqs) || mesh !== region_mesh(r)) && return _system_parts(nothing, mesh)
    (with_new_matrix(sparsity(first(eqs))), residual_scratch(first(eqs)))
end

_first_dir(::AbstractScalarField) = ()
_first_dir(::AbstractVectorField) = (XDir(),)

# a condition that lags the value of a scalar takes the unknown before each pass as its face value, which the
# face-flux correction reads
_reference(bcs, φ, mesh) = nothing
_reference(bcs, φ::AbstractScalarField, mesh) = any(bc -> _lags(bc, mesh), bcs) ? _like(φ) : nothing
_lags(bc, mesh) = LaggedValue <: Base.promote_op(respond, typeof(bc), typeof(BoundaryFace(mesh.faces, one(Int32), one(Int32), one(Int32))), float_type(mesh))

_bind_relaxation(r, φ) = r
_bind_relaxation(::FieldRelaxation, φ) = FieldRelaxation(_like(φ), false)

# serial linear-solver workspace and preconditioner (shared with `preconditioner`, an equation); a
# distributed mesh solves through PETSc, which has its own, or with the diagonal as here (method in Distribute)
function _with_solver(mesh, eqn, solver, preconditioner, unknown, region; kw...)
    # rebuilt before each solve: the equations of a region share its vectors
    work(make, key) = pooled(make, preconditioner isa Own ? nothing : region, (Preconditioner, key...))
    P = preconditioner isa Union{Nothing,Own} ? set_preconditioner(solver, eqn; work) : preconditioner.eqn.preconditioner
    ModelEquation(eqn.type, eqn.model, eqn.equation, Solve.iterates_here(solver) ? _iteration(mesh, eqn, solver, unknown, region) :
        _shared_workspace(region, solver, eqn, _first_dir(unknown)...), P)
end
_iteration(mesh, eqn, solver, unknown, region) =
    Solve.iteration(Solve._check_serial(solver), eqn, _solved(unknown, mesh), mesh, (make, key) -> pooled(make, region, key))

# one Krylov workspace per solver type, array type and size in a region: its equations solve one at a time and start
# from their unknowns
function _shared_workspace(region, setup, eqn, dir...)
    b = _b(eqn, dir...)
    Solve.shares_workspace(Solve._check_serial(setup)) || return _workspace(setup, eqn, dir...)
    pooled(() -> _workspace(setup, eqn, dir...), region, (_workspace, typeof(setup.solver), typeof(b), length(b)))
end

_like(phi::ScalarField) = similar(phi.values)
_like(phi::VectorField) = throw(ArgumentError("FieldRelaxation() of a vector unknown is not supported"))

# NEW SECTION: show

function Base.show(io::IO, ::MIME"text/plain", e::Equation)
    println(io, "Equation for ", e.name, " (", _rank_string(e.unknown), ")")
    print(io, "  ")
    for (i, t) ∈ enumerate(e.eqn.model.terms)
        print(io, i == 1 ? (t.sign < 0 ? "-" : "") : (t.sign < 0 ? " - " : " + "), _term_string(_shown_kind(t)))
    end
    srcs = e.eqn.model.sources
    print(io, " == ")
    isempty(srcs) && print(io, "0")
    for (i, s) ∈ enumerate(srcs)
        neg = _sign(s) < 0
        print(io, i == 1 ? (neg ? "-" : "") : (neg ? " - " : " + "), _source_string(s))
    end
    println(io)
    for t ∈ e.eqn.model.terms
        println(io, "  ", rpad(_shown_kind(t), 11), _scheme_string(t.type))
    end
    for c ∈ e.couplings, t ∈ c.terms
        println(io, "  ", rpad(_shown_kind(t), 11), _scheme_string(t.type), " of another unknown, ", c.implicit ? "implicit in a System" : "explicit")
    end
    println(io, "  boundaries ", join((string(_condition_string(bc), "(", repr(patch_index(bc)), ")") for bc ∈ e.bcs), ", "))
    println(io, "  ", _method_string(e.method), isempty(e.bounds) ? "" : ", bounds $(_bounds_string(e.bounds))")
    print(io, "  last solve ", join((@sprintf("residual %.3e -> %.3e", s.initial_residual, s.final_residual)
        for s ∈ e.stats), ", "))
end
Base.show(io::IO, e::Equation) = print(io, "Equation(", e.name, ")")

_rank_string(φ::AbstractScalarField) = "scalar"
_rank_string(φ::AbstractVectorField) = "vector"
_rank_string(W::StateField) = "state of $(join(keys(W.fields), ", "))"
_term_string(kind) = string(kind, "(…)")
_sign(s) = hasproperty(s, :sign) ? s.sign : 1
_source_string(s) = string(nameof(typeof(s)), "(…)")
_source_string(::PointSource{N,name}) where {N,name} = name === :f ? "f(x, t)" : "$name(…)"
_condition_string(bc) = string(nameof(typeof(bc)))
_condition_string(c::NamedTuple) = join(map(_condition_string, values(c)), "/")
_integrator_string(s) = string(nameof(typeof(s)), "()")
_integrator_string(::RKJST{N}) where N = "RK$N()"
_method_string(s) = "integrator $(_integrator_string(s.integrator))"
_method_string((; setup, relaxation, correctors)::LinearSolve) = "solver     $(nameof(typeof(setup.solver))), " *
    "$(nameof(typeof(setup.preconditioner))), relax $(setup.relax), $(_relaxation_string(relaxation))" *
    (correctors > 0 ? ", correctors $correctors" : "")
_bounds_string(bounds) = join(map(_bound_string, bounds), ", ")
_bound_string(b) = "$(nameof(typeof(b)))()"
_bound_string((lo, hi)::Tuple{Any,Any}) = "[$(_limit_string(lo)), $(_limit_string(hi))]"
_bound_string(b::Tuple) = "by quantity"
_limit_string(x) = x isa Formula ? "field" : string(x)
_relaxation_string(::Nothing) = "no relaxation"
_relaxation_string(r) = string(nameof(typeof(r)), "()")
# a ViscousStress term is bound as a Laplacian with the transpose stress among its explicit parts
_shown_kind(t) = t.type isa Laplacian && t.grad isa Tuple && any(p -> p isa TransposeStress, t.grad) ? :ViscousStress : _kind(t)
_scheme_string(t::Time{S}) where S = string(S isa Type ? nameof(S) : nameof(typeof(S)))
_scheme_string(t::Laplacian{S}) where S = string(S isa Type ? nameof(S) : S)
_scheme_string(t::Divergence) = string(t.scheme)
_scheme_string(t::Deferred) = string(_scheme_string(t.kind), ", explicit")
_scheme_string(t) = ""

function correcting_gradient(e::Equation, φ)
    for t ∈ map(unmarked, e.eqn.model.terms)
        ∇φ = t.flux isa StateFlux ? foot_gradient(t.flux, φ) : e.unknown === φ ? _correction(t.grad) : nothing
        isnothing(∇φ) || return (refresh!(∇φ); ∇φ)
    end
end
_correction(parts::Tuple) = (i = findfirst(p -> p isa NonOrthogonal, parts); isnothing(i) ? nothing : parts[i].grad)
_correction(∇φ) = nothing # of a convection scheme
