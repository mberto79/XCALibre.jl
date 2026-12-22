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
function residual!(R, e::Equation, extra::AbstractSourceTerm...; buffer=nothing)
    m = e.mesh
    F = isnothing(buffer) ? _face_like(e.unknown, m) : buffer
    _refresh!(e, m)
    terms = _without_time(e.eqn.model.terms)
    step = StepData(e.clock)
    g = (; φ=e.unknown, terms, bcs=(shared(e.bcs)..., dependent(e.bcs)...), step, gDiff=m.face_gDiff)
    face_term!(m, F, balance_flux, g)
    surface_sum!((f, s, i, j) -> s*F[f], R, m)
    foreach(t -> _bounded_sum!(R, t, m), terms)
    _cell_balance!(R, e.unknown, terms, _assembly_sources(e.eqn.model, extra), m, step)
    R
end

_face_like(::AbstractScalarField, mesh) = FaceScalarField(mesh)
_face_like(::AbstractVectorField, mesh) = FaceVectorField(mesh)

_without_time(::Tuple{}) = ()
_without_time(terms::Tuple) = ((_is_time(first(terms)) ? () : (first(terms),))..., _without_time(Base.tail(terms))...)

# Σ over the terms `g.terms` of `g.φ` of the flux out of the cell that owns `face`, at the current values
@inline function balance_flux(face, g)
    φP = g.φ[face.P]
    joins_cells(face) && return sum_fluxes(g.terms, zero(φP), face, g.gDiff)
    F = on_patch(g.bcs, face.id) do bc, i
        b = BoundaryFace(getfield(face, :faces), face.id, face.P, i)
        law_flux(g.terms, φP, bc, boundary_law(bc, b, patch_data(bc), (; g.step.time)), b)
    end
    something(F, zero(φP))
end
@inline sum_fluxes(::Tuple{}, F, face, gDiff) = F
@inline sum_fluxes(terms::Tuple, F, face, gDiff) =
    sum_fluxes(Base.tail(terms), _add_flux(F, face_flux(first(terms), face, gDiff)), face, gDiff)

# a φ_P - b of the row a boundary law gives, each component of a vector with its own
@inline function law_flux(terms, φP::Number, bc, r, face, i=nothing)
    a, b = _sum_terms(zero(φP), zero(φP), bc, r, terms, face, i)
    a*φP - b
end
@inline law_flux(terms, φP::SVector, bc, r, face) =
    SVector(map(d -> law_flux(terms, φP[d.value], bc, r, face, d), (XDir(), YDir(), ZDir())))

# the diagonal of a bounded scheme, -φ_P Σ_f ϕ_f over the interior faces and pairs (its boundary rows hold their own)
_bounded_sum!(R, term, mesh) = nothing
function _bounded_sum!(R, term::Operator{<:Any,<:Any,<:Any,<:Divergence{<:Bounded}}, mesh)
    flux, φ, σ = term.flux, term.phi, term.sign
    pair(s) = (out = s.owning ? σ : -σ; -out*flux[s.face.id]*φ[own_cell(s)])
    surface_sum!((f, s, i, j) -> -σ*s*flux[f]*φ[i], R, mesh; init=identity, boundary=nothing, pair)
end

# the implicit and explicit parts of terms and sources in a cell
_cell_balance!(R, φ, terms, sources, mesh, step) =
    isempty(sources) && all(t -> t.type isa Union{Laplacian,Divergence}, terms) ? nothing : _add_cells!(R, φ, terms, sources, mesh.cells, step)
function _add_cells!(R, φ, terms, sources, cells, step)
    foreach_cell(R) do i
        @inbounds begin
            z, F = zero(φ[i]), typeof(step.dt)
            a, b = _cell_fold(terms, zero(F), z, cells, i, (), step, ())
            as, bs = _sources!(sources, φ, cells, i, step, z)
            R[i] += _with_diagonal(a, as)*φ[i] - (b + bs)
        end
    end
end

# NEW SECTION: explicit time integration

# what an equation with an explicit integrator keeps: φⁿ, the residual and the face fluxes, work of the region its
# equations share
struct Stepper{I,W,F}
    integrator::I
    start::W
    residual::W
    fluxes::F
end
stepper(integrator, φ, region, mesh) = Stepper(integrator,
    pooled(() -> _cell_like(φ, mesh), region, (stepper, :start, _kind_of(φ))),
    pooled(() -> _cell_like(φ, mesh), region, (stepper, :residual, _kind_of(φ))), face_work(region, φ, mesh))
stepper(::Nothing, φ, region, mesh) = nothing
_kind_of(::AbstractScalarField) = :scalar
_kind_of(::AbstractVectorField) = :vector
_cell_like(::AbstractScalarField, mesh) = ScalarField(mesh)
_cell_like(::AbstractVectorField, mesh) = VectorField(mesh)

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

Returns the `SolveStats` of the step, one per component, `initial_residual` the root mean square of the residual at
the start; a step whose residual is not finite is not taken.
"""
advance!(e::Equation; kw...) = advance!(() -> nothing, e; kw...)
function advance!(between, e::Equation; dt=e.clock.dt)
    s = e.stepper
    isnothing(s) && throw(ArgumentError("advance!($(e.name)): the equation has no explicit integrator; bind it with " *
        "`integrator=RK2()` (or `FEuler()`, `SSPRK3()`), or solve it with `solve!`"))
    t0, clock, φ, m = device_time(e.unknown), e.clock, e.unknown, e.mesh
    αf = step_alphas(ddt_scheme(e.time_term.type), StepData(clock))[2]
    now = clock.time
    start = now - αf*clock.dt
    steps, stats = stages(s.integrator), e.stats
    φ0 = length(steps) == 1 ? φ : copyto!(s.start, φ)
    for (k, stage) ∈ enumerate(steps)
        clock.time = start + oftype(now, stage.from)*clock.dt
        k == 1 || between()
        residual!(s.residual, e; buffer=s.fluxes)
        if k == 1
            stats = _advance_stats(rms(s.residual, e), e, t0)
            all(r -> isfinite(r.initial_residual), stats) || break
        end
        _update_stage!(stage, φ, φ0, s.residual, e.time_term.flux, only(e.rho_old), αf, dt, m.cells.volume)
        _limit!(e.limit, φ)
        isnothing(e.bounds) ? exchange!(m, φ) : _apply_bounds!(e.bounds, e)
    end
    clock.time = now
    stats = map(r -> (@set r.seconds = device_time(φ) - t0), stats)
    _keep!(e.state, stats)
    length(stats) == 1 ? only(stats) : stats
end

function _update_stage!(stage, φ, φ0, R, ρ, ρ0, αf, dt, V)
    s = in_precision(eltype(V), stage)
    foreach_cell(φ) do i
        @inbounds φ[i] = stage_value(s, φ0[i], φ[i], R[i], stage_densities(s, ρ0[i], ρ[i], αf), cell_dt(dt, i), V[i])
    end
end

# the root mean square over the cells of every rank of each solved component, in one reduction
function rms(R, e::Equation)
    parts, m = solved_components(R, e.state), e.mesh
    sums = global_sum([(sum(abs2, owned(m, x)) for x ∈ parts)..., n_owned_cells(m)], m)
    ntuple(k -> sqrt(sums[k]/sums[end]), length(parts))
end
solved_components(R::AbstractScalarField, ::EquationState{1}) = (R,)
solved_components(R::AbstractVectorField, ::EquationState{N}) where N = (R.x, R.y, R.z)[1:N]

_advance_stats(norms, e, t0) = map(r -> (F = typeof(r); SolveStats(r, F(NaN), 0, true, device_time(e.unknown) - t0)), norms)
