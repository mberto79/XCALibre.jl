export residual!, advance!

# NEW SECTION: the residual of an equation at its unknown

"""
    residual!(R, eqn[, source]; buffer)

`R = A φ - b` of the bound equation `eqn` at the current values of its unknown, without assembling a matrix: per cell
the outward face fluxes of its terms (their explicit parts and boundary laws included) less its sources, integrated
over the cell. The Time term is left out, so `V ∂(ρφ)/∂t = -R`; relaxation, a reference value and the cells a wall
function fixes belong to the matrix and are left out too. Ghost cells of the unknown must be current. `source` is an
extra explicit source, as in `solve!`; `buffer` the face field that takes the fluxes.
"""
residual!(R, e::Equation, extra::AbstractSourceTerm...; buffer=nothing) = _residual!(R, e, extra, buffer)
# `e` an equation, or what this reads of one by the same names
function _residual!(R, e, extra, buffer)
    m = e.mesh
    F = isnothing(buffer) ? _face_buffer(e.unknown, m) : buffer
    _refresh!(e, m)
    terms, step = map(unmarked, filter(!_is_time, e.eqn.model.terms)), StepData(e.clock)
    _balance!(R, e.unknown, terms, _assembly_sources(e.eqn.model, extra), e.bcs, m, step, F)
    foreach(c -> _balance!(R, c, m, step, F; init=identity), e.couplings)
    R
end

# R = init(R) + A φ - b of `terms` on the field φ with the conditions `bcs`, less `sources`; F takes the face fluxes
function _balance!(R, φ, terms, sources, bcs, mesh, step, F; init=zero)
    face_fluxes!(F, φ, terms, bcs, mesh, step)
    surface_sum!((f, s, i, j) -> scaled(s, F[f]), R, mesh; init)
    foreach(t -> _bounded_sum!(R, t, mesh), terms)
    _cell_balance!(R, φ, terms, sources, mesh, step)
end

# the flux of `terms` of φ out of the owner of each face
face_fluxes!(F, φ, terms, bcs, mesh, step) = face_term!(mesh, F, balance_flux,
    (; φ, terms, bcs=_face_conditions(φ, bcs), step, gDiff=mesh.face_gDiff); boundary=true)

_face_conditions(φ, bcs) = (shared(bcs)..., dependent(bcs)...)
_face_conditions(::StateField, bcs) = bcs

# Σ over the terms `g.terms` of `g.φ` of the flux out of the cell that owns `face`, at the current values
@inline balance_flux(face, g) = fold_terms(_with_face_flux, _each(zero, g.φ[face.P]), g.terms, face, g.gDiff)
@inline function balance_flux(face::BoundaryFace, g)
    φP = g.φ[face.cell]
    F = with_condition((bc, i) -> patch_flux(g.terms, φP, bc, BoundaryFace(face.faces, face.index, face.cell, i), g.step), g.bcs, face.index)
    something(F, _each(zero, φP))
end
@inline _with_face_flux(F, t, face, gDiff) = _add_flux(F, face_flux(t, face, gDiff))

# through a boundary face: a φ_P - b by the law of its condition; a state has the conditions of several fields on a patch,
# read together by each term
@inline patch_flux(terms::Tuple, φP, bc, face, step) = law_flux(terms, φP, bc, boundary_law(bc, face, patch_data(bc), (; step.time)), face)
@inline patch_flux(terms::Tuple, φP::Tuple, c, face, step) =
    fold_terms(_with_patch_flux, _each(zero, φP), terms, c, face, step)
@inline _with_patch_flux(F, t, c, face, step) = _add_flux(F, patch_flux(t, c, face, step))

# a φ_P - b of the row a boundary law gives, each component of a vector with its own; what a bounded scheme takes off
# that row is no face flux
@inline function law_flux(terms, φP::Number, bc, r, face, i=nothing)
    a, b = _sum_terms(zero(φP), zero(φP), bc, r, terms, face, i)
    fold_terms(_with_bounded_part, a, terms, face)*φP - b
end
@inline _with_bounded_part(a, t, face) = a + _bounded_part(t, face)
@inline law_flux(terms, φP::SVector, bc, r, face) =
    SVector(map(d -> law_flux(terms, φP[d.value], bc, r, face, d), (XDir(), YDir(), ZDir())))

# the diagonal of a bounded scheme, -φ_P Σ_f ϕ_f
_bounded_sum!(R, term, mesh) = nothing
function _bounded_sum!(R, term::Operator{<:Any,<:Any,<:Any,<:Divergence{<:Bounded}}, mesh)
    flux, φ, σ = term.flux, term.phi, term.sign
    surface_sum!((f, s, i, j) -> -σ*s*flux[f]*φ[i], R, mesh; init=identity,
        pair=s -> -_bounded_part(term, s)*φ[own_cell(s)])
end

# the implicit and explicit parts of terms and sources in a cell
_cell_balance!(R, φ, terms, sources, mesh, step) =
    isempty(sources) && all(t -> t.type isa Union{Laplacian,Divergence,FaceFlux}, terms) ? nothing : _add_cells!(R, φ, terms, sources, mesh.cells, step)
function _add_cells!(R, φ, terms, sources, cells, step, prev=(), rho_prev=())
    foreach_cell(R) do i
        @inbounds begin
            z, F = zero(φ[i]), eltype(φ[i])
            a, b = _cell_fold(terms, zero(F), z, cells, i, prev, step, rho_prev)
            as, bs = _sources!(sources, φ, cells, i, step, z)
            R[i] += _with_diagonal(a, as)*φ[i] - (b + bs)
        end
    end
end

# NEW SECTION: explicit time integration

# what an equation with an explicit integrator keeps: φⁿ (the unknown itself when a single stage reads it), the residual
# and the face fluxes, both work of the region its equations share
struct Stepper{I,W,F}
    integrator::I
    start::W
    residual::W
    fluxes::F
end

"""
    advance!(eqn; dt=clock.dt)
    advance!(between, eqn; dt=clock.dt)

Advances the unknown of an equation bound with an explicit `integrator` over the time step: per stage the residual at the
stage's time and the update of every cell, then its limits, bounds and ghost cells. `between()` runs before each stage after
the first, with the clock at its time, to update what the terms read (face fluxes, properties):

    advance!(T_eqn) do
        flux!(mdotf, rho, U)
    end

`dt` may be an array with the time step of each cell. The density of `Time(ρ, φ)` is linear over the step, from its old level
to its value now, so a uniform φ stays uniform when the mass fluxes satisfy continuity.

Returns the `SolveStats` of the step, one per component, `initial_residual` the norm of the residual at the start relative to
that of ρVφ/Δt; a step whose residual is not finite is not taken.
"""
advance!(e::Equation; kw...) = advance!(() -> nothing, e; kw...)
function advance!(between, e::Equation; dt=e.clock.dt)
    t0 = device_time(e.unknown)
    stats = _advance!(e.method, between, e, dt isa Number ? float_type(mesh(e))(dt) : dt)
    stats = map(r -> (@set r.seconds = device_time(e.unknown) - t0), stats)
    _keep!(e.state, stats)
    Fields.wrote!(e.unknown)
    length(stats) == 1 ? only(stats) : stats
end
_advance!(::LinearSolve, between, e, dt) = throw(ArgumentError("advance!($(e.name)): the equation has no explicit integrator; bind it with " *
    "`integrator=RK2()` (or `FEuler()`, `SSPRK3()`), or solve it with `solve!`"))

function _advance!(s::Stepper, between, e, dt)
    φ, m, clock = e.unknown, mesh(e), e.clock
    t0 = device_time(φ)
    αf = step_alphas(ddt_scheme(e.levels.term.type), StepData(clock))[2]
    now, step = clock.time, dt isa Number ? dt : zero(clock.dt) # cells with steps of their own share no time inside the step
    start = now - αf*step
    stats = e.stats
    s.start === φ || copyto!(s.start, φ)
    try
        for (k, stage) ∈ enumerate(stages(s.integrator))
            clock.time = start + oftype(now, stage.from)*step
            k == 1 || between()
            k == 1 || foreach(g -> g isa Grad && g.kept[] && grad!(g), e.gradients) # the last stage changed φ, not its owner
            residual!(s.residual, e; buffer=s.fluxes)
            if k == 1
                stats = _advance_stats(relative_residuals(s.residual, e, dt, m), e, t0)
                all(r -> isfinite(r.initial_residual), stats) || break
            end
            limit = _clamps(e.bounds)
            _update_stage!(stage, φ, s.start, s.residual, e.levels.term.flux, only(e.levels.coefficient), αf, dt, m.cells.volume, Val(length(stats)), limit)
            exchange!(m, φ)
            isnothing(limit) && foreach(b -> apply_bound!(b, e), e.bounds)
        end
    finally
        clock.time = now
    end
    stats
end
# clamps alone are applied with the update of each cell
_clamps(bounds) = length(bounds) == 1 && only(bounds) isa Tuple ? _pointwise(only(bounds)) : nothing
_pointwise(limits) = any(x -> x isa Pointwise, limits) ? nothing : limits

function _update_stage!(stage, φ, φ0, R, ρ, ρ0, αf, dt, V, solved, limit)
    s = in_precision(eltype(V), stage)
    foreach_cell(φ) do i
        @inbounds φ[i] = _limited(limit, stage_value(s, φ0[i], φ[i], solved_part(solved, R[i]), stage_densities(s, ρ0[i], ρ[i], αf), cell_dt(dt, i), V[i]))
    end
end
@inline _limited(::Nothing, x) = x
@inline _limited((lo, hi)::Tuple, x::Number) = clamp(x, oftype(x, lo), oftype(x, hi))
@inline _limited(limits::Tuple, x::Tuple) = map(_limited, limits, x)

# ‖R‖/‖ρVφ/Δt‖ over the cells of every rank, for each solved component or quantity: the rate of change the residual asks for
# relative to that which would remove φ in one step
function relative_residuals(R, e, dt, m)
    φ, ρ = e.unknown, _values(e.levels.term.flux, m)
    V, Δt = owned(m, m.cell_volume), dt isa Number ? dt : owned(m, dt)
    content(x) = isempty(V) ? zero(eltype(V)) : plain(sum(Broadcast.instantiate(Broadcast.broadcasted((ρ, x, V, Δt) -> abs2(ρ*x*V/Δt), ρ, owned(m, x), V, Δt))))
    n = length(e.stats)
    norms = global_sum([(sum(x -> plain(sum(abs2, owned(m, x))), g) for g ∈ solved_groups(R, n))...,
        (sum(content, g) for g ∈ solved_groups(φ, n))...], m)
    ntuple(k -> _scaled_residual(sqrt(norms[k]), sqrt(norms[n+k])), n)
end
_values(ρ::ConstantScalar, mesh) = ρ.values
_values(ρ, mesh) = owned(mesh, ρ)
# what the statistics of an equation are of: its `n` solved components, or the quantities of a state
solved_groups(R, n) = map(tuple, parts(R)[1:n])
solved_groups(R::StateField, n) = map(parts, values(R.fields))

_advance_stats(norms, e, t0) = map(r -> (F = typeof(r); SolveStats(r, F(NaN), 0, true, device_time(e.unknown) - t0)), norms)
