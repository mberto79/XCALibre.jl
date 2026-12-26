# NEW SECTION: a transport bounded by its face fluxes (MULES, Zalesak's limiter)

# what an equation with `FluxCorrected` bounds keeps: φⁿ, the face flux of its last step, its terms with upwind convection of
# φⁿ (`low`), the flux its own schemes add to them (`added`), and cell work
struct BoundedStepper{I,O,R,F,L,B,W}
    integrator::I
    start::O
    residual::R
    fluxes::F
    low::L
    added::F
    bounds::B
    work::W
end

# explicit equations: φⁿ is the unknown itself when a single stage reads it
function stepper(integrator, bounds, terms, φ, region, mesh, setup)
    i = findfirst(b -> b isa FluxCorrected, bounds)
    isnothing(i) && return Stepper(integrator, length(stages(integrator)) == 1 ? φ : zero(φ), cell_work(region, φ), face_work(region, φ, mesh), setup)
    start = isnothing(region) ? φ : Simulate.old(region, φ) # every pass of a step starts from the old level
    low = _low_order(filter(!_is_time, terms), start)
    BoundedStepper(integrator, start, cell_work(region, φ), FaceScalarField(mesh), low, FaceScalarField(mesh),
        _in(eltype(φ.values), bounds[i].bounds), NamedTuple(k => ScalarField(mesh) for k ∈ (:D, :N, :gain, :loss, :Rgain, :Rloss, :max, :min)))
end
# bounds in the precision of φ
_in(T, b::LocalExtrema) = LocalExtrema(T(b.lo), T(b.hi))
_in(T, (lo, hi)::Tuple) = (T(lo), T(hi))

_low_order(::Tuple{}, φ) = ()
_low_order(terms::Tuple, φ) = (_low_order(first(terms), φ)..., _low_order(Base.tail(terms), φ)...)
_low_order(t::Operator, φ) = (Operator(t.flux, φ, t.sign, t.type),)
_low_order(t::Operator{<:Any,<:Any,<:Any,<:Divergence}, φ) = (Operator(t.flux, φ, t.sign, Divergence(_upwind(t.type.scheme))),)
_low_order(t::Operator{<:Any,<:Any,<:Any,<:FaceFlux}, φ) = ()
_low_order(t::Operator{<:Any,<:Any,<:Any,<:Deferred}, φ) = _low_order(unmarked(t), φ)
_upwind(s) = Upwind()
_upwind(::Bounded) = Bounded(Upwind())

# one Euler step of V ∂(ρφ)/∂t + Σ_f (F_L + λ F_A) = sources: D φ = N - Σ_f λ F_A, with N of the upwind flux F_L of φⁿ and
# λ the largest part of F_A, what the terms add to it at the current iterate, that the bounds allow
function _advance!(s::BoundedStepper, between, e, dt)
    (; start, residual, fluxes, low, added, work) = s
    (; D, N, gain, loss) = work
    φ, m, step, sources = e.unknown, e.mesh, StepData(e.clock), _assembly_sources(e.eqn.model, ())
    cells, V = m.cells, m.cell_volume
    t0, ρ, ρⁿ = device_time(φ), e.levels.term.flux, only(e.levels.coefficient)
    _refresh!(e, m)
    face_fluxes!(added, φ, map(unmarked, filter(!_is_time, e.eqn.model.terms)), e.bcs, m, step)
    face_fluxes!(fluxes, start, low, e.bcs, m, step)
    @. added = added - fluxes
    zero_boundary_faces!(added, m)
    surface_sum!((f, s, i, j) -> s*fluxes[f], N, m)
    foreach(t -> _bounded_sum!(N, t, m), low)
    foreach_cell(D) do i
        @inbounds begin
            z, rate = zero(φ[i]), V[i]/cell_dt(dt, i)
            a, b = _cell_fold(low, z, z, cells, i, (), step, ())
            as, bs = _sources!(sources, φ, cells, i, step, z)
            D[i] = ρ[i]*rate + _with_diagonal(a, as)
            N[i] = ρⁿ[i]*start[i]*rate - N[i] + b + bs
        end
    end
    limit_flux!(s, m)
    @. fluxes = fluxes + added
    surface_sum!((f, s, i, j) -> s*added[f], gain, m)
    foreach_cell(φ) do i
        @inbounds begin
            φⁿ = start[i]
            φ[i] = (N[i] - gain[i])/D[i]
            residual[i] = (ρⁿ[i]*φⁿ - ρ[i]*φ[i])*V[i]/cell_dt(dt, i)
        end
    end
    exchange!(m, φ)
    _advance_stats(rms(solved_groups(residual, 1), m), e, t0)
end

# λ F_A in `added`: R the fractions of what a cell gains and loses by F_A that the room of its upwind value N/D to the bounds takes
function limit_flux!((; start, added, bounds, work)::BoundedStepper, mesh)
    (; D, N, gain, loss, Rgain, Rloss) = work
    hi, lo = work.max, work.min
    extrema!(hi, lo, bounds, start, mesh)
    surface_sum!((gain, loss), mesh) do f, s, i, j
        a = s*added[f]
        (max(-a, zero(a)), max(a, zero(a)))
    end
    foreach_cell(D) do i
        @inbounds begin
            Rgain[i] = _fraction(max(zero(N[i]), hi[i]*D[i] - N[i]), gain[i])
            Rloss[i] = _fraction(max(zero(N[i]), N[i] - lo[i]*D[i]), loss[i])
        end
    end
    exchange!(mesh, (Rgain, Rloss)) # a face reads the cell across it
    face_term!(mesh, added, _limited_flux, added, Rgain, Rloss)
end

extrema!(hi, lo, (a, b)::Tuple, φ, mesh) = (fill!(lo.values, a); fill!(hi.values, b))
function extrema!(hi, lo, b::LocalExtrema, φ, mesh)
    @. hi = φ
    @. lo = φ
    neighbour_sum!((d, i, j) -> (φ[j], φ[j]), (hi, lo), mesh; op=(max, min), init=identity)
    @. hi = min(b.hi, hi)
    @. lo = max(b.lo, lo)
end

# the fraction of the sum of fluxes P the room Q allows
@inline _fraction(Q, P) = P > eps(P) ? clamp(Q/P, zero(P), one(P)) : one(P)

@inline function _limited_flux(face, F, Rgain, Rloss)
    f, P, N = F[face.id], face.P, face.N
    joins_cells(face) || return f
    f*(f > 0 ? min(Rgain[N], Rloss[P]) : min(Rgain[P], Rloss[N]))
end
