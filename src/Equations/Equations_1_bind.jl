export Equation

"""
    Equation{U,...}

A bound equation: its terms with their schemes, the boundary conditions and solver settings of
its unknown, matrix storage, preconditioner and linear-solver workspace. Made by binding a
description, `Time(rho, k) + Divergence(mdotf, k) - Laplacian(μk, k) + Si(Dk, k) == Production(Pk)`,
and solved with `solve!`.
"""
struct Equation{U,E,D,TT,B,SS,R,G,GS,C,X,Y,BD,K,M,CL,O,RO,L,ST,DC,N,F} <: AbstractBoundEquation
    name::Symbol
    unknown::U
    eqn::E          # ModelEquation assembled in place
    seam::D         # the same equation (serial) or its DistributedEqn (distributed mesh)
    time_term::TT
    bcs::B
    setup::SS
    relaxation::R
    final_relax::F  # relax! factor of the final corrector of a step
    correctors::Int
    grad::G         # gradient refreshed before each corrector pass
    gradients::GS   # gradients bound for its terms by the equation, refreshed before each assembly
    correction::C   # face store of the non-orthogonal correction (`nothing` when not corrected)
    presolve::X     # copy of the unknown before the solve (`Explicit()` only)
    reference::Y    # copy of the unknown before each pass, read at Extrapolated patches (`nothing` without)
    bounds::BD
    constraint::K   # cell constraints of boundary conditions, called with the assembled equation
    mesh::M
    clock::CL
    old::O          # old level read by the Time term
    rho_old::RO
    limit::L
    stress::ST      # explicit part of a ViscousStress term (or nothing)
    ddt::DC         # what ddt_correction! reads (`nothing` when not asked or not transient)
    state::EquationState{N,F}
end
nonvalue(@nospecialize(T::Type{<:Equation})) = true

Base.getproperty(e::Equation, s::Symbol) = s === :stats ? getfield(e, :state).stats : getfield(e, s)

"""
    Equation(description; name, region, bcs, schemes, solver, runtime, kwargs...)

Binds an equation description. Each term without a scheme takes the one of `schemes` (the
`Schemes` of the unknown); a gradient a convection scheme requires is the one bound in `bindings`
when there is one (same field, gradient scheme and limiter), which its owner refreshes, otherwise a
new one the equation binds and refreshes before each assembly.

# Keywords

- `name`: name of the unknown, used in messages and `show`.
- `mesh`, `bcs`, `schemes`, `solver` (`SolverSetup`): the mesh, the boundary conditions, schemes and
  solver settings of the unknown.
- `runtime`: the run settings; outside a simulation the default clock takes its time step.
- `relaxation`: `DiagonalDominance()` (default), `Implicit()`, `Explicit()` or `nothing` (no relaxation).
- `final_relax`: factor of `relax!(eqn; final=true)`, the final corrector of a step (default 1, none).
- `correctors`, `grad`: non-orthogonal correction passes of a pressure equation and the bound
  gradient of the unknown refreshed before each pass. With `grad` and a `Corrected()` Laplacian every
  pass adds the explicit non-orthogonal correction, also with `correctors = 0` (one pass);
  `Orthogonal()` adds none.
- `storage`: `nothing` (new storage), `Own()`, or an equation whose matrix storage is shared.
- `preconditioner`: an equation whose preconditioner is shared.
- `bindings`: the `Bindings` of the solver, whose bound gradients a convection scheme uses
  instead of making its own; a `ViscousStress` term reads the gradient of the unknown from them.
- `old`, `rho_old`: the old level of the unknown and of the Time coefficient (default: the unknown
  and the coefficient of the Time term). A scheme with more than one old level (`BDF2`) reads them
  all from the region.
- `bounds`: `NeighbourAverage()` to keep the unknown non-negative after each solve.
- `constraint`: called as `constraint(eqn)` on the assembled equation (wall functions).
- `limit`: `(min, max)` clamp of the unknown after each solve.
- `region`: the region of a simulation: the equation takes its mesh and clock, reads the cell views
  declared on it and is logged by the run. Outside a simulation give `mesh` (and `clock`, default
  a clock at time zero with the time step of `runtime`).
- `petsc_options`: extra PETSc options on a distributed mesh.
- `ddt_correction`: a momentum equation of a pressure–velocity coupling asks for the old levels and work
  arrays of `ddt_correction!` (made only for a transient Time term), as a `NamedTuple`: `pressure = (p, ∇p, laplacian)`
  (Crank–Nicolson; `laplacian` the scheme of the pressure Laplacian), `face_density` (the face density of the corrected volume flux) and `volume_flux` (its
  old level times that of `face_density` is the old mass flux; default: the flux of the Divergence term).
"""
function Equation(model::Model; name::Symbol, region=nothing, mesh=region_mesh(region), bcs, schemes,
        solver, runtime=nothing,
        relaxation::RelaxationMode=DiagonalDominance(), final_relax=1, correctors::Integer=0, grad=nothing,
        storage=nothing, preconditioner=nothing, bindings=nothing, old=nothing, rho_old=nothing,
        bounds=nothing, constraint=nothing, limit=nothing, clock=_clock(region, mesh, runtime),
        petsc_options="", ddt_correction=nothing)
    unknown = _unknown(model, name)
    bcs = specialise(bcs, unknown, mesh, name)
    correctors > 0 && any(t -> _orthogonal(t, schemes), model.terms) && throw(ArgumentError(
        "equation $name: correctors = $correctors (the solver's ncorrectors) needs a Laplacian scheme with " *
        "the non-orthogonal correction; the Laplacian scheme of $name is Orthogonal(): use Corrected() or ncorrectors = 0"))
    common = (; region, mesh, clock)
    bound_terms = map(t -> _bind_term(t, schemes, mesh, common, bcs, bindings), model.terms)
    terms = map(first, bound_terms)
    gradients = (Iterators.flatten(map(last, bound_terms))...,)
    time_term = _time_term(name, terms...)
    _check_correctors(name, correctors, grad, terms)
    stress = _stress(_stress_term(name, model.terms...), unknown, mesh, bcs, bindings, name, region)
    sources = _with_stress(model.sources, stress)
    bound = Model{length(terms),length(sources)}(terms, sources)
    eqn = ModelEquation(_model_kind(unknown), bound, _storage(storage, unknown, mesh, bcs), (), ())
    eqn = _with_solver(mesh, eqn, solver, preconditioner, unknown)
    seam = wrap_eqn(eqn, mesh, solver, launch_config(unknown); petsc_options, label=String(name))
    presolve = relaxation isa Explicit ? _like(unknown) : nothing
    reference = _reference(any(bc -> bc isa Extrapolated, bcs), presolve, correctors, unknown)
    # a Corrected() Laplacian of an equation with its bound gradient (pressure) is corrected whatever correctors
    correction = !isnothing(grad) && any(t -> _diffusion(t, schemes) isa Corrected, model.terms) ?
        FaceScalarField(mesh) : nothing
    F = value_type(mesh)
    N = unknown isa AbstractVectorField ? _mesh_dim(mesh) : 1 # solved components
    state = EquationState{N,F}(ntuple(_ -> SolveStats{F}(), N), false, region !== nothing,
        NTuple{N,SolveStats{F}}[])
    e = Equation(name, unknown, eqn, seam, time_term, bcs, solver, relaxation, F(final_relax), Int(correctors), grad,
        gradients, correction, presolve, reference, bounds, constraint, mesh, clock,
        _old_levels(time_term, region, name, something(old, unknown),
            isnothing(rho_old) ? Discretise._flux_of(time_term) : rho_old)..., limit, stress,
        _ddt_correction(ddt_correction, name, time_term, terms, region, mesh, bcs), state)
    register!(region, e)
    foreach(((k, a),) -> restart_data!(region, Symbol(name, :_, k), a), Discretise.time_state_arrays(time_term))
    e
end

# the state of its Time term (until the time levels live in the region, 8b) and of the linear solver it
# solves through (the seam's: PETSc's on a distributed mesh)
checkpoint_state(e::Equation) = (; time=checkpoint_state(e.time_term), solver=checkpoint_state(e.seam.solver))
restore_state!(e::Equation, data::NamedTuple) = (restore_state!(e.time_term, data.time);
    restore_state!(e.seam.solver, data.solver))

# the old levels the Time term reads: given (one level), or all from the region's store
function _old_levels(term, region, name, old, rho_old)
    N = isnothing(term) ? 1 : previous_levels(Discretise.ddt_scheme(term.type))
    N < 2 && return (old, rho_old)
    isnothing(region) && throw(ArgumentError("equation $name: a $(_scheme_string(term.type)) Time term keeps $N old " *
        "levels, which the driver of a region holds: bind it with `region=`"))
    (ntuple(k -> Simulate.old(region, term.phi, k), N), ntuple(k -> Simulate.old(region, term.flux, k), N))
end

_clock(region, mesh, runtime) = region_clock(region, mesh)
_clock(::Nothing, mesh, runtime::Runtime) = Clock(value_type(mesh); dt=runtime.dt[1])

# the unknown is the field of every term
function _unknown(model, name)
    phi = first(model.terms).phi
    for t ∈ model.terms
        t.phi === phi || throw(ArgumentError(
            "equation $name: every term must act on the same unknown; a $(_kind(t)) term acts on another field"))
    end
    phi
end

_kind(t::Operator) = _kind(t.type)
_kind(::Unbound{K}) where K = nameof(K)
_kind(::Time) = :Time
_kind(::Laplacian) = :Laplacian
_kind(::Divergence) = :Divergence
_kind(::Si) = :Si
_kind(x) = nameof(typeof(x))

# a bound term and the gradients the equation binds for it
_bind_term(t::Operator, schemes, mesh, common, bcs, bindings) = (t, ())
function _bind_term(t::Operator{<:Any,<:Any,<:Any,<:Unbound}, schemes, mesh, common, bcs, bindings)
    op, gradients = _lower(t.type, _flux(t.flux, mesh), t.phi, schemes, common, bcs, bindings)
    (@set(op.sign = t.sign), gradients)
end

_flux(f, mesh) = f
_flux(::One, mesh) = ConstantScalar(one(_get_int(mesh)))

_lower(::Unbound{Time}, flux, phi, schemes, common, bcs, bindings) = (Time{schemes.time}(flux, phi), ())
_lower(u::Unbound{Laplacian}, flux, phi, schemes, common, bcs, bindings) =
    (Laplacian(something(u.scheme, schemes.laplacian), flux, phi), ())
function _lower(u::Unbound{Divergence}, flux, phi, schemes, common, bcs, bindings)
    s = something(u.scheme, schemes.divergence)
    isempty(requires(s)) && return (Divergence(s, flux, phi), ())
    declared = _find(bindings, grad(phi))
    isnothing(declared) || return (Divergence(s, flux, phi, declared), ())
    g = isnothing(bindings) || isnothing(_field_name(bindings, phi)) ?
        Grad(phi; common..., scheme=schemes.gradient, limiter=schemes.limiter, bcs) : bind!(bindings, grad(phi))
    (Divergence(s, flux, phi, g), _with_raw(g, g.raw))
end
# a limited copy of a declared raw gradient: the equation refreshes the raw one first
_with_raw(g, ::Nothing) = (g,)
_with_raw(g, raw) = (raw, g)

_diffusion(t::Operator{<:Any,<:Any,<:Any,<:Unbound{Laplacian}}, schemes) = something(t.type.scheme, schemes.laplacian)
_diffusion(t::Operator{<:Any,<:Any,<:Any,<:Unbound{ViscousStress}}, schemes) = schemes.laplacian
_diffusion(t, schemes) = nothing
_orthogonal(t, schemes) = _diffusion(t, schemes) isa Orthogonal

_lower(::Unbound{ViscousStress}, flux, phi, schemes, common, bcs, bindings) = (Laplacian(schemes.laplacian, flux, phi), ())

_is_stress(::Operator{<:Any,<:Any,<:Any,<:Unbound{ViscousStress}}) = true
_is_stress(_) = false
_stress_term(name) = nothing
function _stress_term(name, t, rest...)
    _is_stress(t) || return _stress_term(name, rest...)
    any(_is_stress, rest) && throw(ArgumentError("equation $name has more than one ViscousStress term"))
    t
end

_stress(::Nothing, U, mesh, bcs, bindings, name, region) = nothing
function _stress(t, U, mesh, bcs, bindings, name, region)
    g = _find(bindings, grad(U))
    isnothing(g) && throw(ArgumentError(
        "equation $name: ViscousStress reads the gradient of $name; bind grad($name) in the bindings passed with bindings="))
    (; cell, explicit) = t.type.scheme
    StressPart(VectorField(mesh), t.flux, something(cell, declared_view(region, t.flux), Some(nothing)), g, bcs,
        explicit, -t.sign)
end

_with_stress(sources, ::Nothing) = sources
_with_stress(sources, s) = (sources..., Source(s.work, s.sign))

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

_storage(::Union{Nothing,Own}, phi::AbstractScalarField, mesh, bcs) = ScalarEquation(phi, bcs)
_storage(::Union{Nothing,Own}, phi::AbstractVectorField, mesh, bcs) = VectorEquation(phi, bcs)
_storage(e::Equation, phi, mesh, bcs) = _storage(e.eqn, phi, mesh, bcs)
_storage(e::ModelEquation, phi, mesh, bcs) = e.equation
_storage(e::AbstractEquation, phi, mesh, bcs) = e

_first_dir(::AbstractScalarField) = ()
_first_dir(::AbstractVectorField) = (XDir(),)

# an Extrapolated patch of a scalar takes the unknown before each pass as its face value, which the
# face-flux correction reads: the pre-solve copy when there is a single pass
_reference(needed, presolve, correctors, phi::AbstractVectorField) = nothing
_reference(needed, presolve, correctors, phi) = !needed ? nothing :
    isnothing(presolve) || correctors > 0 ? _like(phi) : presolve

# serial linear-solver workspace and preconditioner (shared with `preconditioner`, an equation); a
# distributed mesh solves through PETSc, which has its own (method in Distribute)
function _with_solver(mesh, eqn, solver, preconditioner, unknown)
    P = isnothing(preconditioner) ? set_preconditioner(solver, eqn) : preconditioner.eqn.preconditioner
    ModelEquation(eqn.type, eqn.model, eqn.equation, _workspace(solver, eqn, _first_dir(unknown)...), P)
end

_like(phi::ScalarField) = similar(phi.values)
_like(phi::VectorField) = throw(ArgumentError("Explicit() relaxation of a vector unknown is not supported"))

# NEW SECTION: show

function Base.show(io::IO, ::MIME"text/plain", e::Equation)
    println(io, "Equation for ", e.name, " (", e.unknown isa AbstractVectorField ? "vector" : "scalar", ")")
    print(io, "  ")
    for (i, t) ∈ enumerate(e.eqn.model.terms)
        print(io, i == 1 ? (t.sign < 0 ? "-" : "") : (t.sign < 0 ? " - " : " + "), _term_string(_shown_kind(t, e.stress)))
    end
    srcs = e.eqn.model.sources
    print(io, " == ")
    isempty(srcs) && print(io, "0")
    for (i, s) ∈ enumerate(srcs)
        print(io, i == 1 ? (s.sign < 0 ? "-" : "") : (s.sign < 0 ? " - " : " + "), nameof(typeof(s)), "(…)")
    end
    println(io)
    for t ∈ e.eqn.model.terms
        println(io, "  ", rpad(_shown_kind(t, e.stress), 11), _scheme_string(t.type))
    end
    println(io, "  boundaries ", join((string(nameof(typeof(bc)), "(", repr(patch_index(bc)), ")") for bc ∈ e.bcs), ", "))
    println(io, "  solver     ", nameof(typeof(e.setup.solver)), ", ", nameof(typeof(e.setup.preconditioner)),
        ", relax ", e.setup.relax, ", ", _relaxation_string(e.relaxation),
        e.correctors > 0 ? ", correctors $(e.correctors)" : "",
        isnothing(e.bounds) ? "" : ", bounds $(nameof(typeof(e.bounds)))()")
    print(io, "  last solve ", join((@sprintf("residual %.3e -> %.3e", s.initial_residual, s.final_residual)
        for s ∈ e.stats), ", "))
end
Base.show(io::IO, e::Equation) = print(io, "Equation(", e.name, ")")

_term_string(kind) = string(kind, "(…)")
_relaxation_string(::Nothing) = "no relaxation"
_relaxation_string(r) = string(nameof(typeof(r)), "()")
# the implicit part of a ViscousStress term is its Laplacian on the stress viscosity
_shown_kind(t, ::Nothing) = _kind(t)
_shown_kind(t, s) = t.type isa Laplacian && t.flux === s.mu ? :ViscousStress : _kind(t)
_scheme_string(t::Time{S}) where S = string(S isa Type ? nameof(S) : nameof(typeof(S)))
_scheme_string(t::Laplacian{S}) where S = string(S isa Type ? nameof(S) : S)
_scheme_string(t::Divergence) = string(t.scheme)
_scheme_string(t) = ""
