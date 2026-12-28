# NEW SECTION: the implicit step of a state

# the storage of a linearised state beside its `BlockSystem`: the pattern of ∂R/∂W, R and the face fluxes
struct StateSystem{P,S,R,F} <: AbstractEquation
    pattern::P
    scratch::S
    residual::R
    fluxes::F
end
sparsity(s::StateSystem) = s.pattern
residual_scratch(s::StateSystem) = s.scratch

function _system(::Nothing, bound, W::StateField, mesh, bcs, region; name, solver, petsc_options, kw...)
    all(t -> _is_time(t) || has_jacobian(t.flux), bound.terms) || throw(ArgumentError(
        "equation $name: an implicit state needs the `state_jacobian` of each of its fluxes; or advance it with an explicit `integrator`"))
    any(_is_time, bound.terms) || throw(ArgumentError("equation $name: an implicit state needs a `Time` term"))
    pattern, scratch = _system_parts(region, mesh)
    system = StateSystem(pattern, scratch, cell_work(region, W), face_work(region, W, mesh))
    ModelEquation(nothing, bound, system, (), ()), BlockSystem{length(parts(W))}(pattern, mesh, solver; petsc_options, label=String(name))
end

# each quantity keeps old levels and a rate of its own
_quantity_terms(t, W) = map(φ -> Operator(t.flux, φ, t.sign, t.type), W.fields)
function _old_levels(term::Operator{<:Any,<:StateField}, region, name, old, rho_old)
    isnothing(old) && isnothing(rho_old) && !isnothing(region) || throw(ArgumentError(
        "equation $name: an implicit state keeps its old levels in the driver of a region: bind it with `region=` and no `old`"))
    terms = _quantity_terms(term, term.phi)
    levels = map((k, t) -> _old_levels(t, region, Symbol(name, :_, k), nothing, nothing), keys(terms), values(terms))
    map(first, levels), map(last, levels)
end

# one Newton step of V ∂W/∂t + R(W) = 0: (V a₀/Δt + ∂R/∂W) δW = -(V ∂W/∂t + R), W ← W + relax δW, ∂R/∂W that of the fluxes'
# `state_jacobian`; the statistics hold the relative norm of the right-hand side
function _solve!(e::Equation{<:StateField}, extra, reference)
    (; pattern, residual, fluxes) = e.eqn.equation
    blocks = e.method.seam
    (; matrix, b, x) = blocks
    t0, W, m, step, stats = device_time(e.unknown), e.unknown, mesh(e), StepData(e.clock), e.stats
    N = length(parts(W))
    residual!(residual, e; buffer=fluxes)
    foreach((R, t, old, ρ_old) -> _add_cells!(R, t.phi, (t,), (), m.cells, step, old, ρ_old),
        values(residual.fields), values(_quantity_terms(e.levels.term, W)), e.levels.old, e.levels.coefficient)
    norms = relative_residuals(residual, e, e.clock.dt, m)
    iterations, converged = 0, true
    if all(isfinite, norms) # else the driver stops the run
        _linearise!(matrix, e.eqn.model.terms, pattern, e.bcs, m, step)
        foreach(s -> _linearise!(matrix, assembly_source(s), W, m.cells, step), e.eqn.model.sources)
        foreach(((k, R),) -> set_component!(b, R, k, N), enumerate(arrays(residual)))
        b .*= -1
        iterations, converged = solve_from_zero!(blocks)
        foreach(((k, R),) -> get_component!(R, x, k, N), enumerate(arrays(residual)))
        α, limit = value_type(m)(e.method.setup.relax), _clamps(e.bounds)
        foreach_cell(i -> @inbounds(W[i] = _limited(limit, map((w, d) -> w + α*d, W[i], residual[i]))), W)
        exchange!(m, W)
    end
    seconds = device_time(W) - t0
    _keep!(e.state, map(r -> SolveStats(r, oftype(r, NaN), iterations, converged, seconds), norms))
    e.stats
end

# NEW SECTION: the sources of a state

# the sources of each quantity, by name
struct QuantitySources{S<:NamedTuple}
    sources::S
end
# those the equation is written with, `Source((; rhoU=ρg, rhoE=...))`
_state_source(s, W, name) = throw(ArgumentError("equation $name: the sources of a state are given by quantity ($(join(keys(W.fields), ", "))): " *
    "`Source((; $(last(keys(W.fields)))=...))`"))
function _state_source(s::Source{<:NamedTuple}, W, name)
    keys(s.field) ⊆ keys(W.fields) || _state_source(nothing, W, name)
    QuantitySources(map((k, φ) -> haskey(s.field, k) ? (Source(uniform(s.field[k]), s.sign),) : (), _names(W), W.fields))
end
_names(W) = NamedTuple{keys(W.fields)}(keys(W.fields))
function bind_sources(region::Region, name, W::StateField, bindings, N)
    found = map((k, φ) -> bind_sources(region, k, φ, bindings, _solved(φ, region_mesh(region))), keys(W.fields), values(W.fields))
    all(isempty ∘ first, found) && return ((), ())
    ((QuantitySources(NamedTuple{keys(W.fields)}(map(first, found))),), Tuple(unique(objectid, (g for x ∈ found for g ∈ last(x)))))
end
_update_source!(s::QuantitySources, clock) = foreach(q -> update_sources!(q, clock), s.sources)
assembly_source(s::QuantitySources) = map(q -> map(assembly_source, q), s.sources)
_add_cells!(R::StateField, W::StateField, terms, sources, cells, step) =
    foreach(s -> map((r, φ, q) -> isempty(q) ? nothing : _add_cells!(r, φ, (), q, cells, step), values(R.fields), values(W.fields), values(s)), sources)

# their coefficient in the diagonal blocks of ∂R/∂W, each quantity from its first row on
function _linearise!((; nzval, diag_nz)::BlockMatrix, sources::NamedTuple, W, cells, step)
    first_row = 0
    for (φ, q) ∈ zip(values(W.fields), values(sources))
        isempty(q) || _source_blocks!(nzval, diag_nz, q, φ, cells, step, Val(first_row))
        first_row += length(parts(φ))
    end
end
# whole: a matrix equation solves one diagonal for every component and defers the rest, a block holds each
_source_blocks!(nzval, diag_nz, sources, φ, cells, step, row) = foreach_cell(diag_nz) do i
    @inbounds nzval[diag_nz[i]] -= cells.volume[i]*fold_terms(_with_source_block, zero(eltype(nzval)), sources, i, step, row, Val(length(φ[i])))
end
@inline _with_source_block(B, s, i, step, row, n) = B + _block_part(typeof(B), last(coefficients(s, i, step)), row, n)
# the block `M` of zeros but for the coefficient `a` of the quantity of `n` components whose first row follows row `r`
@inline _block_part(::Type{M}, a, ::Val{r}, ::Val{n}) where {M,r,n} = M(ntuple(Val(length(M))) do k
    i, j = mod1(k, size(M, 1)) - r, cld(k, size(M, 1)) - r
    1 ≤ min(i, j) && max(i, j) ≤ n ? eltype(M)(_coefficient(a, i, j)) : zero(eltype(M))
end)
@inline _coefficient(a::Number, i, j) = i == j ? a : zero(a)
@inline _coefficient(a::SVector, i, j) = i == j ? a[i] : zero(eltype(a))
@inline _coefficient(a::SMatrix, i, j) = a[i, j]

# NEW SECTION: its derivatives

# ∂R/∂W + V a₀/Δt from the Jacobians of the fluxes through the faces of each cell, then of its boundary faces
function _linearise!(A::BlockMatrix, terms, (; diag_nz, face_nz), bcs, mesh, step)
    (; nzval, rowptr, colval) = A
    (; cells, faces, cell_faces, cell_nsign, connections, boundary_cellsID, boundary_cells, boundary_cell_faces_range,
        boundary_cell_faces) = mesh
    fluxes, (; type, phi) = filter(!_is_time, terms), find_term(Time, terms)
    scheme, W = ddt_scheme(type), phi
    shared = Discretise._shares_entries(nzval, mesh)
    shared && Discretise.fill_nzval!(nzval)
    foreach_cell(diag_nz) do i
        @inbounds begin
            a = ddt_diagonal(scheme, one(step.dt), cells.volume[i], step)
            D = a*one(eltype(nzval))
            for k ∈ cells.faces_range[i]
                JP, JN = sum_jacobians(fluxes, eltype(nzval), OrientedFace(faces, cells, cell_faces[k], cell_nsign[k]))
                D += JP
                nzval[face_nz[k]] = shared ? nzval[face_nz[k]] + JN : JN
            end
            nzval[diag_nz[i]] = D
        end
    end
    foreach_cell(boundary_cells) do j
        @inbounds for k ∈ boundary_cell_faces_range[j]
            f = boundary_cell_faces[k]
            i = boundary_cellsID[f]
            if is_paired(connections.pair, f)
                s = pair_side(connections, faces, cells, boundary_cellsID, f)
                n = other_cell(s)
                JP, JN = sum_jacobians(fluxes, eltype(nzval), s.face) # in the axes of the owning side
                Q = _state_rotation(eltype(nzval), W[i], n)
                nzval[diag_nz[i]] += s.owning ? JP : -(Q*JN*Q')
                nzval[spindex(rowptr, colval, i, local_index(n))] += s.owning ? JN*Q : -(Q*JP)
            else
                J = with_condition((c, p) -> sum_jacobians(fluxes, eltype(nzval), BoundaryFace(faces, f, i, p), c, step), bcs, f)
                isnothing(J) || (nzval[diag_nz[i]] += J)
            end
        end
    end
end
# the rotation of a state, the vectors among its quantities `w` turned, from the axes beyond a connection to those here
@inline _state_rotation(::Type, w, j) = I
@inline _state_rotation(::Type{M}, w, j::Across) where M = _rotation_blocks(M, j.rotation, w, Val(0))
@inline _rotation_blocks(::Type{M}, R, ::Tuple{}, ::Val{r}) where {M,r} = zero(M)
@inline function _rotation_blocks(::Type{M}, R, w::Tuple, ::Val{r}) where {M,r}
    n = Val(length(first(w)))
    _block_part(M, _turn_of(first(w), R), Val(r), n) + _rotation_blocks(M, R, Base.tail(w), Val(r + length(first(w))))
end
@inline _turn_of(q::Number, R) = one(q)
@inline _turn_of(q::SVector, R) = R
# Σ over the flux terms of (∂F/∂W_P, ∂F/∂W_N) at a face between two cells, and of ∂F/∂W_P at a boundary face
@inline sum_jacobians(terms, M, face) = fold_terms(_with_jacobian, (zero(M), zero(M)), terms, face)
@inline function sum_jacobians(terms, M, face, c, step)
    laws = patch_laws(c, face, step)
    fold_terms(_with_jacobian, zero(M), terms, face, c, laws)
end
@inline _with_jacobian(J, t, at...) = _add_flux(J, scaled(t.sign, state_jacobian(t.flux, at...)))
