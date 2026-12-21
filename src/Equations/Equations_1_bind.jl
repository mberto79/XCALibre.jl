export Equation

# mutable: passed by reference, like Bound (inline copies slow native compilation)
"""
    Equation{U,...}

A bound equation: its terms with their schemes, the boundary conditions and solver settings of
its unknown, matrix storage, preconditioner and linear-solver workspace. Made by binding a
description, `Time(rho, k) + Divergence(mdotf, k) - Laplacian(μk, k) + Si(Dk, k) == Production(Pk)`,
and solved with `solve!`.
"""
mutable struct Equation{U,E,D,TT,SS,R,G,GS,C,X,Y,BD,M,CL,O,RO,L,DC,N,F} <: AbstractBoundEquation
    const name::Symbol
    const unknown::U
    const eqn::E          # ModelEquation assembled in place
    const seam::D         # the same equation (serial) or its DistributedEqn (distributed mesh)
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
- `preconditioner`: an equation whose preconditioner is shared.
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
- `ddt_correction`: the old levels and work arrays of `ddt_correction!` (made only for a transient Time term), as a
  `NamedTuple`: `face_density` (the face density of a corrected mass flux) or `volume_flux` (a corrected volume flux,
  weighed by the face value of `rD·ρ`; default: the mass flux of the Divergence term); `nothing` for none. Default: what
  the flow model of `region` declares for its momentum equation.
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
    (; name, region=r, bcs=n.boundaries[name], schemes=n.schemes[name], solver=n.solvers[name],
        bounds=isnothing(spec) ? nothing : spec.bounds, storage=_shared(r, phi), bindings=Bindings(r))
end
_from_region(::Nothing, phi) = throw(ArgumentError(
    "Equation: give `name`, `bcs`, `schemes` and `solver`, or `region` to take them from the name of its unknown"))
_shared(r, phi) = nothing
function _shared(r, phi::AbstractScalarField)
    i = findfirst(e -> e isa Equation && e.unknown isa AbstractScalarField, r.equations)
    isnothing(i) ? nothing : r.equations[i]
end

function _equation(model::Model; name::Symbol, region=nothing, mesh=region_mesh(region), bcs, schemes,
        solver, time=_time_scheme(region),
        relaxation::RelaxationMode=DiagonalDominance(), final_relax=1, correctors::Integer=0, grad=nothing,
        storage=nothing, preconditioner=nothing, bindings=nothing, old=nothing, rho_old=nothing,
        bounds=nothing, limit=nothing, clock=region_clock(region, mesh),
        petsc_options=PETSC_OPTIONS[], ddt_correction=_ddt_of(region, name))
    unknown = _unknown(model, name)
    bcs = specialise(bcs, unknown, mesh, name)
    check_cell_sources(bcs, model.sources, mesh, name)
    correctors > 0 && any(t -> _orthogonal(t, schemes), model.terms) && throw(ArgumentError(
        "equation $name: correctors = $correctors (the solver's ncorrectors) needs a Laplacian scheme with " *
        "the non-orthogonal correction; the Laplacian scheme of $name is Orthogonal(): use Corrected() or ncorrectors = 0"))
    common = (; region, mesh, clock)
    _stress_term(name, model.terms...)
    # a Corrected() Laplacian of an equation with its bound gradient (pressure) keeps its correction per face
    correction = !isnothing(grad) && any(t -> _diffusion(t, schemes) isa Corrected, model.terms) ?
        FaceScalarField(mesh) : nothing
    ∇φ, gradients = any(t -> _reads_gradient(t, schemes), model.terms) ?
        _unknown_gradient(unknown, grad, schemes, common, bcs, bindings) : (nothing, ())
    N = unknown isa AbstractVectorField ? _mesh_dim(mesh) : 1 # solved components
    terms = map(t -> _bind_term(t, schemes, (; common..., time, ∇φ, correction, solved=N)), model.terms)
    time_term = _time_term(name, terms...)
    _check_correctors(name, correctors, grad, terms)
    user, source_gradients = bind_sources(region, name, unknown, bindings, N)
    gradients = (gradients..., source_gradients...)
    sources = (model.sources..., user...)
    bound = Model{length(terms),length(sources)}(terms, sources)
    eqn = ModelEquation(_model_kind(unknown), bound, _storage(storage, unknown, mesh, bcs, region), (), ())
    eqn = _with_solver(mesh, eqn, solver, preconditioner, unknown, region)
    seam = wrap_eqn(eqn, mesh, solver; petsc_options, label=String(name))
    presolve = relaxation isa Explicit ? _like(unknown) : nothing
    reference = _reference(any(bc -> bc isa Extrapolated, bcs), presolve, correctors, unknown)
    F = value_type(mesh)
    state = EquationState{N,F}(ntuple(_ -> SolveStats{F}(), N), false, region !== nothing,
        NTuple{N,SolveStats{F}}[])
    e = Equation(name, unknown, eqn, seam, time_term, bcs, solver, relaxation, F(final_relax), Int(correctors), grad,
        gradients, correction, presolve, reference, bounds, mesh, clock,
        _old_levels(time_term, region, name, old, rho_old)..., limit,
        _ddt_correction(ddt_correction, name, time_term, terms, region, mesh, bcs), state)
    register!(region, e)
    e
end

# the state of the linear solver it solves through (the seam's: PETSc's on a distributed mesh)
checkpoint_state(e::Equation) = (; solver=checkpoint_state(e.seam.solver))
restore_state!(e::Equation, data::NamedTuple) = restore_state!(e.seam.solver, data.solver)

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

_ddt_of(region, name) = ddt_correction_of(region.models, name)
_ddt_of(::Nothing, name) = nothing

# a region made without `Configuration` numerics (a model test) runs steady
_time_scheme(r::Region) = hasproperty(r.numerics, :time) ? r.numerics.time : SteadyState()
_time_scheme(::Nothing) = SteadyState()

# the unknown is the field of every term
function _unknown(model, name)
    phi = first(model.terms).phi
    for t ∈ model.terms
        t.phi === phi || throw(ArgumentError(
            "equation $name: every term must act on the same unknown; a $(_kind(t)) term acts on another field"))
        _check_source_coefficient(name, t)
    end
    phi
end

# a vector or matrix coefficient of Si needs a vector unknown (one coefficient per component)
_check_source_coefficient(name, t) = nothing
_check_source_coefficient(name, ::Operator{<:Union{AbstractVectorField,AbstractTensorField},<:AbstractScalarField,<:Any,Si}) =
    throw(ArgumentError("equation $name: Si takes a vector or matrix coefficient only on a vector unknown"))

_kind(t::Operator) = _kind(t.type)
_kind(::Unbound{K}) where K = nameof(K)
_kind(::Time) = :Time
_kind(::Laplacian) = :Laplacian
_kind(::Divergence) = :Divergence
_kind(::Si) = :Si
_kind(x) = nameof(typeof(x))

# the bound term; `b` holds the common keywords, the cell gradient ∇φ of the unknown and the face store of a correction
_bind_term(t::Operator, schemes, b) = t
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
_diffusion(t, schemes) = nothing
_orthogonal(t, schemes) = _diffusion(t, schemes) isa Orthogonal

_reads_gradient(t::Operator{<:Any,<:Any,<:Any,<:Unbound{Divergence}}, schemes) =
    !isempty(requires(something(t.type.scheme, schemes.divergence)))
_reads_gradient(t::Operator{<:Any,<:Any,<:Any,<:Unbound{ViscousStress}}, schemes) = true
_reads_gradient(t::Operator{<:AbstractTensorField,<:Any,<:Any,<:Unbound{Laplacian}}, schemes) = true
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

_is_stress(::Operator{<:Any,<:Any,<:Any,<:Unbound{ViscousStress}}) = true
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

_storage(::Union{Nothing,Own}, phi::AbstractScalarField, mesh, bcs, region) = ScalarEquation(_system_parts(region, mesh, bcs)...)
_storage(::Union{Nothing,Own}, phi::AbstractVectorField, mesh, bcs, region) = VectorEquation(_system_parts(region, mesh, bcs)..., mesh)
_storage(e::Equation, phi, mesh, bcs, region) = _storage(e.eqn, phi, mesh, bcs, region)
_storage(e::ModelEquation, phi, mesh, bcs, region) = e.equation
_storage(e::AbstractEquation, phi, mesh, bcs, region) = e

# the sparsity pattern and residual scratch of a new matrix storage: those of the region's equations, the pattern
# when equal (a periodic pair extends it)
_system_parts(::Nothing, mesh, bcs) = (Sparsity(mesh, bcs), residual_scratch(mesh))
function _system_parts(r::Region, mesh, bcs)
    eqs = [e.eqn.equation for e ∈ r.equations if e isa Equation]
    isempty(eqs) && return _system_parts(nothing, mesh, bcs)
    s = Sparsity(mesh, bcs)
    i = findfirst(eq -> sparsity(eq) == s, eqs)
    (isnothing(i) ? s : sparsity(eqs[i]), residual_scratch(first(eqs)))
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
    P = isnothing(preconditioner) ? set_preconditioner(solver, eqn) : preconditioner.eqn.preconditioner
    ModelEquation(eqn.type, eqn.model, eqn.equation, _shared_workspace(region, solver, eqn, _first_dir(unknown)...), P)
end

# one Krylov workspace per solver type, precision, array type and size in a region: its equations solve one at a time
# and start from their unknowns
function _shared_workspace(region::Region, setup, eqn, dir...)
    b = _b(eqn, dir...)
    Solve.shares_workspace(setup) || return _workspace(setup, eqn, dir...)
    for e ∈ region.equations
        e isa Equation && Solve.shares_workspace(e.setup) && typeof(e.setup.solver) == typeof(setup.solver) || continue
        c = _b(e.eqn, _first_dir(e.unknown)...)
        typeof(c) == typeof(b) && length(c) == length(b) && return e.eqn.solver
    end
    _workspace(setup, eqn, dir...)
end
_shared_workspace(::Nothing, setup, eqn, dir...) = _workspace(setup, eqn, dir...)

_like(phi::ScalarField) = similar(phi.values)
_like(phi::VectorField) = throw(ArgumentError("Explicit() relaxation of a vector unknown is not supported"))

# NEW SECTION: show

function Base.show(io::IO, ::MIME"text/plain", e::Equation)
    println(io, "Equation for ", e.name, " (", e.unknown isa AbstractVectorField ? "vector" : "scalar", ")")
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
_sign(s) = hasproperty(s, :sign) ? s.sign : 1
_source_string(s) = string(nameof(typeof(s)), "(…)")
_source_string(s::Union{PointSource,FieldSource}) = _source_string(s.src)
_source_string(s::FunctionSource) = "f(x, t)"
_relaxation_string(::Nothing) = "no relaxation"
_relaxation_string(r) = string(nameof(typeof(r)), "()")
# a ViscousStress term is bound as a Laplacian with the transpose stress among its explicit parts
_shown_kind(t) = t.type isa Laplacian && t.grad isa Tuple && any(p -> p isa TransposeStress, t.grad) ? :ViscousStress : _kind(t)
_scheme_string(t::Time{S}) where S = string(S isa Type ? nameof(S) : nameof(typeof(S)))
_scheme_string(t::Laplacian{S}) where S = string(S isa Type ? nameof(S) : S)
_scheme_string(t::Divergence) = string(t.scheme)
_scheme_string(t) = ""
