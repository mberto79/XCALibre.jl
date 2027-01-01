# NEW SECTION: the discrete adjoint of a steady run of any algorithm

# One pass of a steady algorithm from its solved fields and face flux, w ← P(w, p), with each linear solve replaced by a sweep
# x ← x + D⁻¹(b - Ax), has the fixed point of the run and a derivative that reaches a few cells only. With J(w, p) read from the fields of
# the pass, (I - ∂P/∂w)ᵀλ = ∂J/∂w and dJ/dp = ∂J/∂p + λᵀ∂P/∂p.

const CHUNK = 8 # derivatives a pass carries
const SWEEP = ScopedValue(false)

function sweep!(d::DualEqn, x, component)
    (; diag_nz, Fx) = d.eqn.equation
    A, b = _A(d.eqn), _b(d.eqn, component)
    nzval, colval, rowptr = _nzval(A), _colval(A), _rowptr(A)
    foreach_cell(Fx) do i
        @inbounds begin
            r = b[i]
            for k ∈ rowptr[i]:(rowptr[i+1] - 1)
                r -= nzval[k]*x[colval[k]]
            end
            Fx[i] = x[i] + r/nzval[diag_nz[i]]
        end
    end
    copyto!(x, Fx)
    z = zero(float_type(d.mesh))
    z, z, 1, true
end

function adjoint_gradient(case, objective::Union{CellSum,PatchSum}, p::AbstractVector)
    F = float(eltype(p))
    D = Dual{ForwardDiff.Tag{typeof(adjoint_gradient),F},F,CHUNK}
    sim = run!(case(p))
    sim.status === :converged || throw(ArgumentError("adjoint_gradient needs a converged run, and this one ended with $(sim.status): give its " *
        "`time` a `stop_when=Converged(...)` that it reaches"))
    w = [Array{F}(a) for a ∈ unknowns(sim)]
    dual = started(case(D.(p)))
    check_fixed_point(dual, w, sim)
    ∂P, g = pass_derivative(dual, objective, w, p, sim)
    λ = solve_transposed(sparse(I - ∂P), g)
    dJ = zeros(F, length(p))
    for block ∈ Iterators.partition(eachindex(p), CHUNK)
        q = [D(p[i], Partials(ntuple(k -> F(k ≤ length(block) && block[k] == i), CHUNK))) for i ∈ eachindex(p)]
        s = started(case(q))
        x = unknowns(s)
        load!(x, w)
        pass!(s, x, sim.clock)
        total = objective(s, q) + sum(((r, x),) -> sum(λ[r] .* Array(x)), zip(offsets(w), x))
        foreach(k -> dJ[block[k]] = partials(total, k), eachindex(block))
    end
    dJ
end

# Aᵀλ = g: a direct factorisation while it fits in `memory` (bytes), an incomplete one as the preconditioner of a Krylov method beyond
function solve_transposed(A, g; memory=Sys.free_memory())
    F = umfpack_symbolic!(UmfpackLU(Float64.(A)), nothing) # UMFPACK has no other precision
    needed = factorisation_memory(F)
    needed ≤ memory && return oftype(g, lu!(F)'\Float64.(g))
    @info "adjoint_gradient: the LU factorisation of the adjoint system may need $(round(needed/2^30; digits=1)) GiB, more than is free: solved by iterations, which is slow"
    Aᵀ, ϵ = sparse(A'), eps(eltype(g))
    λ, stats = bicgstab(Aᵀ, g; M=ilu0(Aᵀ), ldiv=true, rtol=ϵ^eltype(g)(0.6), atol=zero(ϵ), itmax=5000)
    stats.solved || error("adjoint_gradient: the adjoint system did not converge in $(stats.niter) iterations")
    λ
end

# the bytes that the analysis of UMFPACK foresees: 20 for an entry of the factors in its symmetric ordering, 8 of them the value, else its upper bound
factorisation_memory((; info)::UmfpackLU) = info[37] > 0 ? 20info[37] : info[4]*info[22]

function only_region(sim)
    regions = values(sim.regions)
    r = first(regions)
    m = region_mesh(r)
    length(regions) == 1 && !steps(r) && !(m isa DistributedMesh) || throw(ArgumentError(
        "adjoint_gradient takes a steady case of one region on one process"))
    all(e -> !(e isa Equation) || Equations._has_matrix(e) && !(e.unknown isa StateField), r.equations) || throw(ArgumentError(
        "adjoint_gradient takes equations with a matrix each: a density-based algorithm marches its state"))
    r
end
started(sim) = (only_region(sim); with_logger(() -> start_run!(sim; iterations=typemax(Int) ÷ 2), NullLogger()))
# the solved fields, with the number of their components that are, and the face flux the run carries
carried(r) = [[(e.unknown, length(e.stats)) for e ∈ r.equations if e isa Equation]; [(e.field, 1) for e ∈ r.register.entries if e.oriented]]
unknowns(sim) = Any[a for (φ, n) ∈ carried(only_region(sim)) for a ∈ arrays(φ)[1:n]]
offsets(w) = (stops = cumsum(length.(w)); [stop - length(a) + 1:stop for (a, stop) ∈ zip(w, stops)])

# one pass from the unknowns `x`, at the time of `clock`: what follows from them is made as at the start of a run
function pass!(s, x, clock)
    set_clock!(s.clock, clock)
    run, given = first(s.runs), map(copy, x)
    (; region, algorithm) = run
    changed() = foreach(((φ, _),) -> wrote!(φ), carried(region))
    changed()
    with(SWEEP => true) do
        Driver._launched(run) do
            foreach(derived!, algorithm.models)
            start_up!(region, algorithm, nothing)
            foreach(derived!, algorithm.models)
            derived!(algorithm)
            foreach(copyto!, x, given) # the flux a start makes is not that of the run
            changed()
            begin_step!(s)
            solve_step!(s)
            end_step!(s)
        end
    end
end

# the pass leaves the converged run as it is
function check_fixed_point(dual, w, sim)
    x = unknowns(dual)
    load!(x, w)
    pass!(dual, x, sim.clock)
    for (x, w) ∈ zip(x, w)
        d = norm(value.(Array(x)) - w)
        d ≤ 1e-4*max(norm(w), eps(eltype(w))) || throw(ArgumentError("adjoint_gradient: a pass from the solved fields of the run moves them by " *
            "$(d/norm(w)) of their size: converge the run further, with tighter linear solves"))
    end
end

# NEW SECTION: its derivative

# ∂P/∂w and ∂J/∂w
function pass_derivative(dual, objective, w, p, sim)
    x, mesh, rows = unknowns(dual), region_mesh(only_region(dual)), offsets(w)
    at = (; graph=cell_graph(mesh), face_anchors(mesh)...)
    reach = pass_reach(dual, x, w, at, sim)
    for wider ∈ 0:3 # a probe may miss the widest reach
        ∂P, g = coloured_derivative(dual, objective, x, w, rows, at, reach + wider, eltype(first(x)).(p), sim)
        agrees(∂P, g, dual, objective, x, w, rows, eltype(first(x)).(p), sim) && return ∂P, g
    end
    error("adjoint_gradient: the derivative of a pass is not that of its neighbourhoods: a term of this case reads values far away " *
        "(an average over a patch), which the adjoint of a flow does not take")
end

# the cell a value belongs to, for a value on a face the one that owns it, and the value of that cell in each `slot`
on_cells(w, at) = length(w) == length(at.graph)
anchor(w, at, i) = on_cells(w, at) ? i : at.cell[i]
value_index(w, at, slot, cell) = on_cells(w, at) ? cell : at.faces[slot, cell]

function coloured_derivative(dual, objective, x, w, rows, at, reach, q, sim)
    F, n = eltype(first(w)), length(at.graph)
    colours = colour(at.graph, 2reach)
    seeds = [(a, slot, c) for c ∈ 1:maximum(colours) for a ∈ eachindex(w) for slot ∈ 1:(on_cells(w[a], at) ? 1 : size(at.faces, 1))]
    I, J, V, g = Int[], Int[], F[], zeros(F, sum(length, rows))
    for batch ∈ Iterators.partition(seeds, CHUNK)
        used = unique(last.(batch))
        owners = Dict(c => nearest(at.graph, colours, c, reach) for c ∈ used)
        load!(x, w)
        for (k, (a, slot, c)) ∈ enumerate(batch)
            seed!(x[a], k, (value_index(w[a], at, slot, i) for i ∈ findall(==(c), colours)))
        end
        pass!(dual, x, sim.clock)
        # the unknown that the k-th derivative at cell i is of, 0 for none
        function column(k, i)
            a, slot, c = batch[k]
            o = owners[c][i]
            j = o == 0 ? 0 : value_index(w[a], at, slot, o)
            j == 0 ? 0 : rows[a][j]
        end
        record!(f, i, v) = foreach(eachindex(batch)) do k
            ∂ = partials(v, k)
            j = iszero(∂) ? 0 : column(k, i)
            j == 0 || f(j, ∂)
        end
        for b ∈ eachindex(w), (i, v) ∈ enumerate(Array(x[b]))
            record!((j, ∂) -> (push!(I, rows[b][i]); push!(J, j); push!(V, ∂)), anchor(w[b], at, i), v)
        end
        foreach(((i, v),) -> record!((j, ∂) -> g[j] += ∂, i, v), contributions(objective, HostFields(only_region(dual)), q))
    end
    sparse(I, J, V, length(g), length(g)), g
end

load!(x, w) = foreach((x, w) -> copyto!(x, eltype(x).(w)), x, w)
# one in the k-th derivative of the values `indices` of x (0: none)
function seed!(x, k, indices)
    host = Array(x)
    foreach(i -> i > 0 && (host[i] = with_partial(host[i], one(value(host[i])), k)), indices)
    copyto!(x, host)
end

direction(w::Vector) = eltype(w).(sin.(1:length(w)))

# the most cells away a pass carries a change, from some cells changed at once each
function pass_reach(dual, x, w, at, sim)
    n, reach = length(at.graph), 1
    probes = unique(round.(Int, range(1, n; length=min(n, 8CHUNK))))
    for batch ∈ Iterators.partition(probes, CHUNK)
        load!(x, w)
        for a ∈ eachindex(w), (k, c) ∈ enumerate(batch)
            seed!(x[a], k, (i for i ∈ eachindex(w[a]) if anchor(w[a], at, i) == c))
        end
        pass!(dual, x, sim.clock)
        distances = map(c -> distances_from(at.graph, c), batch)
        for b ∈ eachindex(w), (i, v) ∈ enumerate(Array(x[b])), k ∈ eachindex(batch)
            iszero(partials(v, k)) || (reach = max(reach, distances[k][anchor(w[b], at, i)]))
        end
    end
    reach
end

# whether a direction through ∂P and ∂J/∂w and through the pass agree
function agrees(∂P, g, dual, objective, x, w, rows, q, sim)
    v = direction(g)
    load!(x, w)
    foreach(a -> copyto!(x[a], with_partial.(eltype(x[a]).(w[a]), v[rows[a]], 1)), eachindex(w))
    pass!(dual, x, sim.clock)
    direct = reduce(vcat, [partials.(Array(x[a]), 1) for a ∈ eachindex(w)])
    dJ = partials(objective(dual, q), 1)
    near(a, b, size) = norm(a - b) ≤ 100*eps(eltype(g))^eltype(g)(0.7)*size
    near(∂P*v, direct, norm(direct)) && near(dot(g, v), dJ, sum(abs, g))
end

# NEW SECTION: cells that do not see each other

# the cells beside each cell, across connections too
function cell_graph(mesh)
    m = adapt(CPU(), mesh)
    graph = [Int.(m.cell_neighbours[r]) for r ∈ m.cells.faces_range]
    (; face, partner) = m.connections
    for (f, g) ∈ zip(face, partner)
        a, b = m.boundary_cellsID[f], m.boundary_cellsID[g]
        push!(graph[a], b); push!(graph[b], a)
    end
    graph
end
# the cell that owns each face, and the faces of each cell it owns: `faces[slot, cell]`, 0 where it has fewer
function face_anchors(mesh)
    cell = [Int(first(c)) for c ∈ Array(mesh.face_ownerCells)]
    count = zeros(Int, length(mesh.cells))
    slot = [count[c] += 1 for c ∈ cell]
    faces = zeros(Int, maximum(slot), length(count))
    foreach((f, c) -> faces[slot[f], c] = f, eachindex(cell), cell)
    (; cell, faces)
end
# f(cell, distance) for the cells within `far` of those in `front`, `seen(cell)` true at its second visit
function spread(f, graph, front, far, seen)
    for n ∈ 1:far
        next = Int[]
        for a ∈ front, b ∈ graph[a]
            seen(b) || (f(b, a, n); push!(next, b))
        end
        isempty(next) && return
        front = next
    end
end
function distances_from(graph, start)
    d = fill(-1, length(graph))
    d[start] = 0
    spread((b, a, n) -> d[b] = n, graph, [start], length(graph), b -> d[b] >= 0)
    d
end
# a colour for each cell that no other within `far` cells has
function colour(graph, far)
    c, visit, taken = (zeros(Int, length(graph)) for _ ∈ 1:3)
    for i ∈ eachindex(graph)
        visit[i] = i
        spread((b, a, n) -> (visit[b] = i; c[b] > 0 && (taken[c[b]] = i)), graph, [i], far, b -> visit[b] == i)
        c[i] = findfirst(!=(i), taken)
    end
    c
end
# the cell of colour `c` within `reach` of each cell, 0 for none
function nearest(graph, colours, c, reach)
    owner = [colours[i] == c ? i : 0 for i ∈ eachindex(graph)]
    spread((b, a, n) -> owner[b] = owner[a], graph, findall(==(c), colours), reach, b -> owner[b] > 0)
    owner
end
