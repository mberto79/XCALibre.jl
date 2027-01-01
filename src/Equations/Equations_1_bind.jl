export Equation

# mutable: passed by reference, like Bound (inline copies slow native compilation)
"""
    Equation{U,...}

A bound equation: its terms with their schemes, the boundary conditions and solver settings of
its unknown, matrix storage, preconditioner and linear-solver workspace. Made by binding a
description, `Time(rho, k) + Divergence(mdotf, k) - Laplacian(μk, k) + Si(Dk, k) == Production(Pk)`,
and solved with `solve!`.
"""
mutable struct Equation{U,E,D,CP,TT,SS,R,G,GS,C,X,Y,BD,M,CL,O,RO,L,DC,ST,N,F} <: AbstractBoundEquation
    const name::Symbol
    const unknown::U
    const eqn::E          # ModelEquation assembled in place
    const seam::D         # the same equation (serial) or its DistributedEqn (distributed mesh)
    const couplings::CP   # its terms on other unknowns
    const time_term::TT
    const bcs # untyped, as Configuration.boundaries
    const setup::SS
    const relaxation::R
    const final_relax::F  # relax! factor of the final corrector of a step
    const correctors::Int
    const grad::G         # gradient refreshed before each corrector pass
    const gradients::GS   # gradients bound for its terms by the equation, refreshed before each assembly
    const correction::C   # face store of the non-orthogonal correction (`nothing` when not corrected)
    const presolve::X     # copy of the unknown before the solve (`Explicit()` only)
    const reference::Y    # copy of the unknown before each pass, read at Extrapolated patches (`nothing` without)
    const bounds::BD
    const mesh::M
    const clock::CL
    const old::O          # old level read by the Time term
    const rho_old::RO
    const limit::L
    const ddt::DC         # what ddt_correction! reads (`nothing` when not asked or not transient)
    const stepper::ST     # its explicit integrator and stage work (`nothing`: solved implicitly, with a matrix)
    const state::EquationState{N,F}
end
nonvalue(@nospecialize(T::Type{<:Equation})) = true

Base.getproperty(e::Equation, s::Symbol) = s === :stats ? getfield(e, :state).stats : getfield(e, s)

"""
    Equation(description; region, kwargs...)
    Equation(description; name, region, bcs, schemes, solver, kwargs...)

Binds an equation description. Without `name` the unknown is found among the fields of `region` and its
name gives the schemes, boundary conditions, solver settings and declared bounds, and the scalar equations
of the region share one matrix storage. Each term without a scheme takes the one of `schemes` (the
`Schemes` of the unknown). The cell gradient of the unknown that its terms read (a convection scheme that
requires it, a `Corrected()` Laplacian, a `ViscousStress`) is `grad` when given, else the one bound in
`bindings` when there is one (same field, gradient scheme and limiter), which its owner refreshes, otherwise
a new one the equation binds and refreshes before each assembly.

Every term acts on the unknown, but those marked `Implicit(term)` or `Explicit(term)` may act on another scalar field of
the region (or of `bindings`), whose boundary conditions and schemes they take.

# Keywords

- `name`: name of the unknown, used in messages and `show`.
- `mesh`, `bcs`, `schemes`, `solver` (`SolverSetup`): the mesh, the boundary conditions, schemes and
  solver settings of the unknown.
- `time`: the time scheme of its Time term, the region's (`Configuration(time=...)`); `SteadyState()` outside a region.
- `relaxation`: `DiagonalDominance()` (default), `Implicit()`, `Explicit()` or `nothing` (no relaxation).
- `final_relax`: factor of `relax!(eqn; final=true)`, the final corrector of a step (default 1, none).
- `correctors`, `grad`: non-orthogonal correction passes of a pressure equation and the bound
  gradient its terms read, refreshed before each pass: of the unknown, or a least-squares `Grad` of a
  `FaceJump` balanced with it (p_rgh with gravity); with `grad` a `Corrected()` Laplacian keeps its
  correction per face (`correction`) for the flux correction of a pressure–velocity coupling.
- `storage`: `nothing` (new storage), `Own()`, or an equation whose matrix storage is shared.
- `preconditioner`: an equation whose preconditioner is shared, or `Own()` for one kept while other equations are solved.
- `bindings`: the `Bindings` of the solver, whose bound gradient of the unknown the terms use
  instead of making their own.
- `old`, `rho_old`: an Euler Time term that reads these fields as the old level of the unknown and of its
  coefficient instead of the levels the region keeps; outside a region the default is the unknown and the
  coefficient as they are at assembly.
- `bounds`: `NeighbourAverage()` to keep the unknown non-negative after each solve.
- `limit`: `(min, max)` clamp of the unknown after each solve.
- `region`: the region of a simulation: the equation takes its mesh and clock, reads the cell views
  declared on it and is logged by the run. Outside a simulation give `mesh` (and `clock`, default
  a clock at time zero with unit time step).
- `petsc_options`: extra PETSc options on a distributed mesh.
- `integrator`: an explicit integrator (`FEuler()`, `RK2()`, `SSPRK3()`, ...): the equation has no matrix and takes no
  `solver`, and is advanced with `advance!`. Needs a Time term.
- `ddt_correction`: the old levels and work arrays of `ddt_correction!` (made only for a transient Time term), as a
  `NamedTuple`: `face_density` (the face density of a corrected mass flux) or `volume_flux` (a corrected volume flux,
  weighed by the face value of `rD·ρ`; default: the mass flux of the Divergence term) and `memory`, a [`FluxMemory`](@ref);
  `nothing` for none. Default: what the flow model and the algorithm of `region` declare for its momentum equation.
"""
function Equation(model::Model; name=nothing, region=nothing, kwargs...)
    isnothing(name) || return _equation(model; name, region, kwargs...)
    _equation(model; merge(_from_region(region, _unknown(model, :equation)), values(kwargs))...)
end

# the settings of an unknown found by its name in the region: its schemes, boundary conditions, solver and declared
# bounds, the matrix storage the region's scalar equations share
# and the gradients bound on the region
function _from_region(r::Region, phi)
    name = findfirst(f -> f === phi, r.fields)
    isnothing(name) && throw(ArgumentError(
        "Equation: its unknown is none of the region's fields ($(join(keys(r.fields), ", "))); give `name`, `bcs`, `schemes` and `solver`"))
    n = r.numerics
    spec = get(r.declarations, name, nothing)
    (; name, region=r, bcs=n.boundaries[name], schemes=n.schemes[name], solver=get(n.solvers, name, nothing),
        bounds=isnothing(spec) ? nothing : spec.bounds, storage=_shared(r, phi), bindings=Bindings(r))
end
_from_region(::Nothing, phi) = throw(ArgumentError(
    "Equation: give `name`, `bcs`, `schemes` and `solver`, or `region` to take them from the name of its unknown"))
_shared(r, phi) = nothing
_has_matrix(e) = e isa Equation && isnothing(e.stepper)
function _shared(r, phi::AbstractScalarField)
    i = findfirst(e -> _has_matrix(e) && e.unknown isa AbstractScalarField, r.equations)
    isnothing(i) ? nothing : r.equations[i]
end

function _equation(model::Model; name::Symbol, region=nothing, mesh=region_mesh(region), bcs, schemes,
        solver=nothing, integrator::Union{Nothing,AbstractIntegrator}=nothing, time=_time_scheme(region),
        relaxation::RelaxationMode=isnothing(integrator) ? DiagonalDominance() : nothing, final_relax=1, correctors::Integer=0, grad=nothing,
        storage=nothing, preconditioner=nothing, bindings=nothing, old=nothing, rho_old=nothing,
        bounds=nothing, limit=nothing, clock=region_clock(region, mesh),
        petsc_options=PETSC_OPTIONS[], ddt_correction=_ddt_of(region, name))
    unknown = _unknown(model, name)
    own, others = _split_terms(model.terms, unknown)
    bcs = _conditions(bcs, unknown, mesh, name)
    check_cell_sources(bcs, model.sources, mesh, name)
    _check_integration(integrator, solver, name, bcs, relaxation, correctors)
    isnothing(bounds) || unknown isa AbstractScalarField || throw(ArgumentError("equation $name: `bounds` are of a scalar unknown"))
    isnothing(limit) || !(unknown isa AbstractVectorField) || throw(ArgumentError("equation $name: `limit` is of a scalar unknown or a state"))
    unknown isa StateField && !(isempty(model.sources) && all(t -> _kind(t) === :Time || t.type isa StateFlux, model.terms)) && throw(ArgumentError(
        "equation $name: a state takes `Time` and flux terms (`InviscidFlux`, `ViscousFlux` or a `StateFlux` of your own), no sources yet"))
    correctors > 0 && any(t -> _orthogonal(t, schemes), own) && throw(ArgumentError(
        "equation $name: correctors = $correctors (the solver's ncorrectors) needs a Laplacian scheme with " *
        "the non-orthogonal correction; the Laplacian scheme of $name is Orthogonal(): use Corrected() or ncorrectors = 0"))
    common = (; region, mesh, clock)
    _stress_term(name, own...)
    # a Corrected() Laplacian of an equation with its bound gradient (pressure) keeps its correction per face
    correction = !isnothing(grad) && any(t -> _diffusion(t, schemes) isa Corrected, own) ?
        FaceScalarField(mesh) : nothing
    ∇φ, gradients = any(t -> _reads_gradient(t, schemes), own) ?
        _unknown_gradient(unknown, grad, schemes, common, bcs, bindings) : (nothing, ())
    isnothing(integrator) || (gradients = _refreshed(∇φ)) # every stage reads it anew, whoever bound it
    N = _solved(unknown, mesh)
    terms = map(t -> _bind_term(t, schemes, (; common..., time, ∇φ, correction, solved=N)), own)
    couplings = _couplings(others, unknown, name, bindings, region, mesh, clock, time)
    time_term = _time_term(name, terms...)
    _check_correctors(name, correctors, grad, terms)
    user, source_gradients = bind_sources(region, name, unknown, bindings, N)
    gradients = (gradients..., source_gradients...)
    sources = (model.sources..., user...)
    bound = Model{length(terms),length(sources)}(terms, sources)
    eqn, seam = _system(integrator, bound, unknown, mesh, bcs, region; name, solver, storage, preconditioner, petsc_options)
    presolve = relaxation isa Explicit ? _like(unknown) : nothing
    reference = _reference(any(bc -> bc isa Extrapolated, bcs), presolve, correctors, unknown)
    F = float_type(mesh)
    state = EquationState{N,F}(ntuple(_ -> SolveStats{F}(), N), false, region !== nothing,
        NTuple{N,SolveStats{F}}[])
    e = Equation(name, unknown, eqn, seam, couplings, time_term, bcs, solver, relaxation, F(final_relax), Int(correctors), grad,
        gradients, correction, presolve, reference, bounds, mesh, clock,
        (isnothing(integrator) ? _old_levels(time_term, region, name, old, rho_old) :
            ((), _start_density(time_term, region, name, rho_old)))..., _bound_limit(limit, unknown),
        _ddt_correction(isnothing(integrator) ? ddt_correction : nothing, name, time_term, terms, region, mesh),
        stepper(integrator, unknown, region, mesh), state)
    register!(region, e)
    e
end

# solved components, or quantities of a state
_solved(::AbstractScalarField, mesh) = 1
_solved(::AbstractVectorField, mesh) = _mesh_dim(mesh)
_solved(W::StateField, mesh) = length(W.fields)

# a state takes the conditions of the fields its terms read, by name, together on each patch
_conditions(bcs, ::StateField, mesh, name) = throw(ArgumentError(
    "equation $name: the conditions of a state are those of the fields its terms read, by name: `bcs=(; U=..., p=...)`"))
_conditions(bcs, φ, mesh, name) = specialise(bcs, φ, mesh, name)
function _conditions(bcs::NamedTuple, ::StateField, mesh, name)
    foreach(k -> foreach(bc -> check_bound(bc, mesh, k), bcs[k]), keys(bcs))
    map((c...) -> NamedTuple{keys(bcs)}(c), map(unconnected, values(bcs))...)
end

# the limits of a state are those of its quantities, by name
_bound_limit(limit, φ) = limit
_bound_limit(::Nothing, ::StateField) = nothing
function _bound_limit(limit, W::StateField)
    limit isa NamedTuple && keys(limit) ⊆ keys(W.fields) || throw(ArgumentError(
        "`limit` of a state gives (lo, hi) by quantity ($(join(keys(W.fields), ", "))), got $limit"))
    map(k -> get(limit, k, nothing), keys(W.fields))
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
    eqn = _with_solver(mesh, eqn, solver, preconditioner, unknown, region)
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
    isnothing(solver) && throw(ArgumentError("equation $name has no solver settings: give `solver=` (`solvers=($name=...,)` " *
        "in `Configuration`), or an explicit `integrator=`"))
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
checkpoint_state(e::Equation) = _has_matrix(e) ? (; solver=checkpoint_state(e.seam.solver)) : nothing
restore_state!(e::Equation, data::NamedTuple) = restore_state!(e.seam.solver, data.solver)
# the residual at which a steady run takes the equation as converged
convergence(e::Equation, name) = isnothing(e.setup) ? 0 : e.setup.convergence
# a state has settings by quantity: those without are not tested, and with none at all the run goes on to its end
convergence(e::Equation{<:StateField}, name) =
    _quantity_convergence(e.setup, name)
_quantity_convergence(::Nothing, name) = 0
_quantity_convergence(s::SolverSetup, name) = s.convergence
_quantity_convergence(s::NamedTuple, name) = isempty(s) ? 0 : haskey(s, name) ? s[name].convergence : Inf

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
    Simulate.conserved!(region, term.phi, term.flux)
    keeps_rate(s) || return levels
    source = zero(term.phi)
    keep_rate!(region, Symbol(name, :_ddt0), term.phi, term.flux, zero(term.phi), source)
    (source, ())
end

_ddt_of(region, name) = ddt_correction_of(region.models, name, _flux_memory(region.numerics))
_flux_memory(numerics) = hasproperty(numerics, :algorithm) && hasproperty(numerics.algorithm, :flux_memory) ? numerics.algorithm.flux_memory : nothing
_ddt_of(::Nothing, name) = nothing

# a region made without `Configuration` numerics (a model test) runs steady
_time_scheme(r::Region) = hasproperty(r.numerics, :time) ? r.numerics.time : SteadyState()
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

# the bound term; `b` holds the common keywords, the cell gradient ∇φ of the unknown and the face store of a correction
_bind_term(t::Operator, schemes, b) = t
_bind_term(t::Operator{<:Any,<:Any,<:Any,<:Deferred}, schemes, b) = _mark(Deferred, _bind_term(unmarked(t), schemes, b))
_bind_term(t::Operator{<:Union{AbstractVectorField,AbstractTensorField},<:AbstractVectorField,<:Any,Si}, schemes, b) =
    Operator(SolvedPart{b.solved}(t.flux), t.phi, t.sign, t.type)
function _bind_term(t::Operator{<:Any,<:Any,<:Any,<:Unbound}, schemes, b)
    op = _lower(t.type, _flux(t.flux, b.mesh), t.phi, schemes, b)
    @set op.sign = t.sign
end

_flux(f, mesh) = f
_flux(::One, mesh) = ConstantScalar(one(_get_int(mesh)))

# `t` bound as an equation on `region` binds it, ∇φ the cell gradient of its unknown: for a model that evaluates the
# face fluxes of a term of another model's equation (the work of the momentum stress)
bind_term(t::Operator, schemes, region, ∇φ) = _bind_term(t, schemes, (; region, mesh=region_mesh(region),
    clock=region.clock, time=_time_scheme(region), ∇φ, correction=nothing, solved=t.phi isa AbstractVectorField ? _mesh_dim(region_mesh(region)) : 1))

_lower(::Unbound{Time}, flux, phi, schemes, b) = Time{b.time}(flux, phi)
function _lower(u::Unbound{Laplacian}, flux, phi, schemes, b)
    s = something(u.scheme, schemes.laplacian)
    Operator(flux, phi, 1, Laplacian{Linear}(), _nonorthogonal(s, b.∇φ, b.correction))
end
# a tensor coefficient: the normal diffusivity in the matrix, the cross diffusion explicit
function _lower(u::Unbound{Laplacian}, K::AbstractTensorField, phi, schemes, b)
    s = something(u.scheme, schemes.laplacian)
    Operator(NormalDiffusivity(K, face_normals(K)), phi, 1, Laplacian{Linear}(),
        (_nonorthogonal(s, b.∇φ, b.correction)..., CrossDiffusion(K, b.∇φ)))
end
function _lower(u::Unbound{Divergence}, flux, phi, schemes, b)
    s = something(u.scheme, schemes.divergence)
    isempty(requires(s)) ? Divergence(s, flux, phi) : Divergence(s, flux, phi, b.∇φ)
end
# the implicit Laplacian on μ with the explicit rest ∇·(μ dev2(∇Uᵀ)) and the non-orthogonal correction as face fluxes
function _lower(u::Unbound{ViscousStress}, flux, phi, schemes, b)
    stress = (TransposeStress(b.∇φ, something(u.scheme.cell, declared_view(b.region, flux), Some(nothing))),)
    Operator(flux, phi, 1, Laplacian{Linear}(), (_nonorthogonal(schemes.laplacian, b.∇φ, nothing)..., stress...))
end

_nonorthogonal(::Orthogonal, ∇φ, store) = ()
_nonorthogonal(::Corrected, ∇φ, store) = (NonOrthogonal(∇φ, store),)

_diffusion(t::Operator{<:Any,<:Any,<:Any,<:Unbound{Laplacian}}, schemes) = something(t.type.scheme, schemes.laplacian)
_diffusion(t::Operator{<:Any,<:Any,<:Any,<:Unbound{ViscousStress}}, schemes) = schemes.laplacian
_diffusion(t::Marked, schemes) = _diffusion(unmarked(t), schemes)
_diffusion(t, schemes) = nothing
_orthogonal(t, schemes) = _diffusion(t, schemes) isa Orthogonal

_reads_gradient(t::Operator{<:Any,<:Any,<:Any,<:Unbound{Divergence}}, schemes) =
    !isempty(requires(something(t.type.scheme, schemes.divergence)))
_reads_gradient(t::Operator{<:Any,<:Any,<:Any,<:Unbound{ViscousStress}}, schemes) = true
_reads_gradient(t::Operator{<:AbstractTensorField,<:Any,<:Any,<:Unbound{Laplacian}}, schemes) = true
_reads_gradient(t::Marked, schemes) = _reads_gradient(unmarked(t), schemes)
_reads_gradient(t, schemes) = _diffusion(t, schemes) isa Corrected

# the cell gradient of the unknown its terms read and those the equation refreshes before each assembly: the
# equation's `grad` (refreshed before each pass), one declared in `bindings` (refreshed by its owner) or a new one
function _unknown_gradient(phi, pass_grad, schemes, common, bcs, bindings)
    isnothing(pass_grad) || return (pass_grad, ())
    declared = _find(bindings, grad(phi))
    isnothing(declared) || return (declared, ())
    # a limited copy of a raw gradient declared in `bindings` reads it, refreshed by its owner
    g = isnothing(bindings) || isnothing(_field_name(bindings, phi)) ?
        Grad(phi; common..., scheme=schemes.gradient, limiter=schemes.limiter, bcs) : bind!(bindings, grad(phi))
    (g, (g,))
end

# a gradient with the raw one it limits, each computed from the current field
_refreshed(::Nothing) = ()
_refreshed(g) = isnothing(g.raw) ? (g,) : (g.raw, g)

_is_stress(::Operator{<:Any,<:Any,<:Any,<:Unbound{ViscousStress}}) = true
_is_stress(t::Marked) = _is_stress(unmarked(t))
_is_stress(_) = false
_stress_term(name) = nothing
function _stress_term(name, t, rest...)
    _is_stress(t) || return _stress_term(name, rest...)
    any(_is_stress, rest) && throw(ArgumentError("equation $name has more than one ViscousStress term"))
    t
end

find_term(::Type{K}, e::Equation) where K = find_term(K, e.eqn.model.terms)

_is_time(::Operator{<:Any,<:Any,<:Any,<:Time}) = true
_is_time(_) = false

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

_storage(::Union{Nothing,Own}, phi::AbstractScalarField, mesh, bcs, region) = ScalarEquation(_system_parts(region, mesh)...)
_storage(::Union{Nothing,Own}, phi::AbstractVectorField, mesh, bcs, region) = VectorEquation(_system_parts(region, mesh)..., mesh)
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

# an Extrapolated patch of a scalar takes the unknown before each pass as its face value, which the
# face-flux correction reads: the pre-solve copy when there is a single pass
_reference(needed, presolve, correctors, phi::AbstractVectorField) = nothing
_reference(needed, presolve, correctors, phi) = !needed ? nothing :
    isnothing(presolve) || correctors > 0 ? _like(phi) : presolve

# serial linear-solver workspace and preconditioner (shared with `preconditioner`, an equation); a
# distributed mesh solves through PETSc, which has its own (method in Distribute)
function _with_solver(mesh, eqn, solver, preconditioner, unknown, region)
    # rebuilt before each solve: the equations of a region share its vectors
    work(make, key) = pooled(make, preconditioner isa Own ? nothing : region, (Preconditioner, key...))
    P = preconditioner isa Union{Nothing,Own} ? set_preconditioner(solver, eqn; work) : preconditioner.eqn.preconditioner
    ModelEquation(eqn.type, eqn.model, eqn.equation, _shared_workspace(region, solver, eqn, _first_dir(unknown)...), P)
end

# one Krylov workspace per solver type, array type and size in a region: its equations solve one at a time and start
# from their unknowns
function _shared_workspace(region, setup, eqn, dir...)
    b = _b(eqn, dir...)
    Solve.shares_workspace(Solve._check_serial(setup)) || return _workspace(setup, eqn, dir...)
    pooled(() -> _workspace(setup, eqn, dir...), region, (_workspace, typeof(setup.solver), typeof(b), length(b)))
end

_like(phi::ScalarField) = similar(phi.values)
_like(phi::VectorField) = throw(ArgumentError("Explicit() relaxation of a vector unknown is not supported"))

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
    println(io, _has_matrix(e) ? "  solver     $(nameof(typeof(e.setup.solver))), $(nameof(typeof(e.setup.preconditioner)))" *
        ", relax $(e.setup.relax), $(_relaxation_string(e.relaxation))" : "  integrator $(_integrator_string(e.stepper.integrator))",
        e.correctors > 0 ? ", correctors $(e.correctors)" : "",
        isnothing(e.bounds) ? "" : ", bounds $(nameof(typeof(e.bounds)))()")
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
_source_string(s::Union{PointSource,FieldSource}) = _source_string(s.src)
_source_string(s::FunctionSource) = "f(x, t)"
_condition_string(bc) = string(nameof(typeof(bc)))
_condition_string(c::NamedTuple) = join(map(_condition_string, values(c)), "/")
_integrator_string(s) = string(nameof(typeof(s)), "()")
_integrator_string(::RKJST{N}) where N = "RK$N()"
_relaxation_string(::Nothing) = "no relaxation"
_relaxation_string(r) = string(nameof(typeof(r)), "()")
# a ViscousStress term is bound as a Laplacian with the transpose stress among its explicit parts
_shown_kind(t) = t.type isa Laplacian && t.grad isa Tuple && any(p -> p isa TransposeStress, t.grad) ? :ViscousStress : _kind(t)
_scheme_string(t::Time{S}) where S = string(S isa Type ? nameof(S) : nameof(typeof(S)))
_scheme_string(t::Laplacian{S}) where S = string(S isa Type ? nameof(S) : S)
_scheme_string(t::Divergence) = string(t.scheme)
_scheme_string(t::Deferred) = string(_scheme_string(t.kind), ", explicit")
_scheme_string(t) = ""
