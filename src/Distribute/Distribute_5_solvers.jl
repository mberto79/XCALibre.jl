export DistributedEqn

# serial ModelEquation on the rank-local mesh plus its distributed solver, mesh and Partition; the
# reference cell's local id is cached at construction, 0 when another rank owns it
struct DistributedEqn{E<:ModelEquation,S,M<:DistributedMesh,P<:Partition,T}
    eqn::E
    solver::S
    mesh::M
    partition::P
    ref_cell::Int
    ref_lid::Int
    red::Vector{T}            # local (num, den) of the initial and final residual per component, all-reduced in one call
    transposed::Base.RefValue{Any} # PETSc's solver of the transposed system, made at its first solve, where `solver` is an iteration of our own
end
function DistributedEqn(eqn, solver, dmesh::DistributedMesh)
    n = _n_components(eqn, dmesh)
    DistributedEqn(eqn, solver, dmesh, getfield(dmesh, :partition), 1, _ref_local(dmesh, 1), zeros(eltype(_nzval(_A(eqn))), 4n), Ref{Any}(nothing))
end
const IteratedHere = DistributedEqn{<:ModelEquation,<:Solve.Iteration}

_n_components(::ModelEquation{<:VectorModel}, dmesh) = n_components(dmesh) # solved components
_n_components(_, dmesh) = 1

# local id of an original global cell id on this rank's owned block, 0 when not owned
function _ref_local(dm::DistributedMesh, cellID)
    n = getfield(dm, :partition).n_owned
    lid = findfirst(==(cellID), view(getfield(dm, :orig_cells), 1:n))
    lid === nothing ? 0 : Int(lid)
end

_comm(deqn::DistributedEqn) = getfield(Solve._mesh(deqn), :comm)

# seam method: below-API distributed layer. wrap_eqn builds the DistributedEqn; an Equation
# assembles its raw eqn but solves through the wrapper
function Solve.wrap_eqn(eqn, dmesh::DistributedMesh, setup;
        petsc_options="", label="")
    solver = eqn.solver isa Solve.Iteration ? eqn.solver : _distributed_solver(setup.precision, eqn, dmesh, setup; petsc_options, label)
    DistributedEqn(eqn, solver, dmesh)
end

# PETSc preconditions and keeps its workspace; an equation without PETSc options that takes the diagonal is solved by the iterations of a serial mesh
Equations._with_solver(mesh::DistributedMesh, eqn, solver, preconditioner, unknown, region; petsc_options="", label="") =
    Solve.iterates_here(solver) && solver.preconditioner isa Jacobi && isnothing(solver.smoother) && isempty(_options_for(petsc_options, label)) ?
        ModelEquation(eqn.type, eqn.model, eqn.equation, Equations._iteration(mesh, eqn, solver, unknown, region), Solve._inert_preconditioner()) : eqn
# a String reaches every solve; a NamedTuple keyed by equation name (checked when the simulation binds) adds
# per-equation options after `all`
_options_for(o::AbstractString, label) = String(o)
_options_for(o::NamedTuple, label) = strip(string(get(o, :all, ""), " ", isempty(label) ? "" : get(o, Symbol(label), "")))

Solve.solve_system!(mesh, deqn::IteratedHere, setup, φ, component; kw...) =
    (read_ghosts!(mesh, φ); _then_exchange!(mesh, φ, solve_system!(mesh, deqn.eqn, setup, φ, component; kw...)))
Solve.solve_from_zero!(mesh, deqn::IteratedHere, setup, φ, component; kw...) = _then_exchange!(mesh, φ, solve_from_zero!(mesh, deqn.eqn, setup, φ, component; kw...))
Solve.solve_components!(solve!, mesh, deqn::IteratedHere, setup, U, N; fresh=true) =
    (solve! === solve_from_zero! || read_ghosts!(mesh, U); _then_exchange!(mesh, U, solve_components!(solve!, mesh, deqn.eqn, setup, U, N; fresh)))
_then_exchange!(mesh, φ, result) = (exchange!(mesh, φ); result)

Solve.solve_system!(mesh, deqn::DistributedEqn, setup, φ, component; kw...) =
    only(_solve_reduced!(mesh, deqn, φ, get_values(φ, nothing), _b(deqn.eqn, component), (_solve_owned!(deqn, φ, component; kw...) for _ ∈ 1:1)))
# the components of a vector share the matrix and its preconditioner
Solve._solve_components!(::Nothing, ::typeof(solve_system!), mesh, deqn::DistributedEqn, setup, U, ::Val{N}; fresh) where N =
    _solve_reduced!(mesh, deqn, U, Columns(U, Val(N)), Columns(_b(deqn.eqn), Val(N)),
        (_solve_owned!(deqn, parts(U)[k], (XDir(), YDir(), ZDir())[k]; fresh=fresh && k == 1) for k ∈ 1:N))

# `solves` of the values `x` of φ, one by one: residuals before, on ghosts that are current, and after, one exchange and one all-reduce
function _solve_reduced!(mesh, deqn, φ, x, b, solves)
    read_ghosts!(mesh, φ)
    before = _local_residual(deqn, x, b)
    results = Tuple(collect(solves))
    exchange!(mesh, φ)
    after = _local_residual(deqn, x, b)
    red = deqn.red
    for k ∈ eachindex(results)
        red[4k - 3:4k] .= (before[1][k], before[2][k], after[1][k], after[2][k])
    end
    _allreduce!(deqn)
    map(eachindex(results), results) do k, (iterations, converged)
        Solve._scaled_residual(red[4k - 3], red[4k - 2]), Solve._scaled_residual(red[4k - 1], red[4k]), iterations, converged
    end
end

function Solve.solve_from_zero!(mesh, deqn::DistributedEqn, setup, φ, component; fresh=true)
    fill!(φ.values, 0)
    result = _solve_owned!((@set deqn.solver = with_tolerances(deqn.solver, setup)), φ, component; fresh)
    exchange!(mesh, φ)
    result
end

with_tolerances(s, setup) = pset_tolerances!(s, setup.atol, setup.rtol, nothing)

# (iterations, converged) of the solve
_solve_owned!(deqn, result, component; fresh=true, renew=fresh) = begin
    fresh ? passemble!(deqn.solver, deqn.eqn, deqn.partition; component, renew) : prhs!(deqn.solver, _b(deqn.eqn, component))
    psolve!(deqn.solver, result.values)
    piterations(deqn.solver), pconverged(deqn.solver)
end

# PETSc's transposed solve; no residuals, whose ghost columns would need the adjoint exchange
function Equations.solve_transpose!(mesh, deqn::DistributedEqn, setup, λ, g)
    setup.precision isa Solve.FullPrecision || throw(ArgumentError(
        "the transposed solve on a distributed mesh is in full precision: give `precision=FullPrecision()`"))
    solver = _transposing(mesh, deqn, setup)
    GC.@preserve g begin # PETSc borrows it
        passemble!(solver, _nzval(_A(deqn.eqn)), g)
        psolve_transpose!(solver, λ.values)
    end
    exchange!(mesh, λ)
    NaN, NaN, piterations(solver), pconverged(solver)
end
_transposing(mesh, deqn::DistributedEqn, setup) = deqn.solver
_transposing(mesh, deqn::IteratedHere, setup) = @something deqn.transposed[] (deqn.transposed[] = PETScSolver(deqn.eqn, mesh, setup))

# all-reduces issued by the solver seams since load; budgeted per iteration in test/gate/distributed.jl
const ALLREDUCE_COUNT = Ref(0)

# owned rows only (ghost CSR rows are garbage by design); identical value on every rank
function Solve.residual(deqn::DistributedEqn, component)
    red = deqn.red
    fill!(red, zero(eltype(red)))
    read_ghosts!(Solve._mesh(deqn), get_phi(deqn.eqn))
    red[1], red[2] = map(only, _local_residual(deqn, get_values(get_phi(deqn.eqn), component), _b(deqn.eqn, component)))
    _allreduce!(deqn)
    Solve._scaled_residual(red[1], red[2])
end

# (Σ|b - Ax|, Σ|Dx|) over the owned rows, of a number or a vector per cell
function _local_residual(deqn::DistributedEqn, x, b)
    (; A, diag_nz) = deqn.eqn.equation
    rows, nzval = Solve.Rows(_nzval(A), _colval(A), _rowptr(A), nothing), _nzval(A)
    foreach_sum(zero(SVector{2,eltype(x)}), view(deqn.eqn.equation.R, 1:deqn.partition.n_owned)) do i
        @inbounds SVector(abs.(b[i] - Solve.row(rows, x, i)), abs.(nzval[diag_nz[i]]*x[i]))
    end
end

_allreduce!(deqn) = (ALLREDUCE_COUNT[] += 1; MPI.Allreduce!(deqn.red, +, _comm(deqn)); nothing)

# `cellID` is an original global cell id; only the owning rank edits its row
function Solve.setReference!(deqn::DistributedEqn, pRef, cellID)
    pRef === nothing && return nothing
    lid = cellID == deqn.ref_cell ? deqn.ref_lid : _ref_local(Solve._mesh(deqn), cellID)
    lid == 0 || setReference!(deqn.eqn, pRef, lid)
    nothing
end

Solve.cell_value(dm::DistributedMesh, v, cellID) =
    (i = _ref_local(dm, cellID); global_sum(i == 0 ? zero(eltype(v)) : sum(view(v, i:i)), dm))

# NEW SECTION: block systems

# a block matrix through PETSc: `A` holds its entries row by row, the unknowns of a cell in consecutive rows
struct PETScBlockSolver{S,M,V} <: AbstractDistributedSolver
    petsc::S
    A::M
    R::V
    n_owned::Int
end
function Solve.block_solver(dmesh::DistributedMesh, B::BlockMatrix, setup; petsc_options="", label="")
    Solve.check_block_setup(dmesh, setup)
    A = Solve.expanded(B)
    PETScBlockSolver(PETScSolver(A, dmesh, setup; petsc_options, label, block=Solve.block_size(B)), A, block_vector(B),
        getfield(dmesh, :partition).n_owned)
end
Solve.residual_sums!(s::PETScBlockSolver, B, b, x) = Solve.block_residual!(s.R, B, b, x, s.n_owned)
function Solve.solve_block!(s::PETScBlockSolver, B, b, x, setup)
    Solve.expand!(_nzval(s.A), B)
    passemble!(s.petsc, _nzval(s.A), b)
    psolve!(s.petsc, x)
    piterations(s.petsc), pconverged(s.petsc)
end

# NEW SECTION: reduction + mesh seams (extend the serial identities from Solvers)

Solve.is_report_rank(dm::DistributedMesh) = MPI.Comm_rank(getfield(dm, :comm)) == 0
Solve.global_any(flag::Bool, dm::DistributedMesh) =
    (ALLREDUCE_COUNT[] += 1; MPI.Allreduce(Int(flag), max, getfield(dm, :comm)) > 0)

Solve.global_sum(v, dm::DistributedMesh) =
    (ALLREDUCE_COUNT[] += 1; MPI.Allreduce(v, +, getfield(dm, :comm)))
# as the numbers they hold, whose sum is an operation of MPI's own
function Solve.global_sum(v::SVector{N,E}, dm::DistributedMesh) where {N,E<:Union{Real,SVector}}
    ALLREDUCE_COUNT[] += 1
    r = Ref(v)
    MPI.Allreduce!(MPI.RBuffer(MPI.IN_PLACE, r, N*_numbers(E), MPI.Datatype(eltype(E))), +, getfield(dm, :comm))
    r[]
end
Solve.global_sum!(v, dm::DistributedMesh) = copyto!(v, Solve.global_sum(Array(v), dm))

Solve.global_min(v, dm::DistributedMesh) =
    (ALLREDUCE_COUNT[] += 1; MPI.Allreduce(v, min, getfield(dm, :comm)))
Simulate.allreduce(dm::DistributedMesh, op, x) = (ALLREDUCE_COUNT[] += 1; MPI.Allreduce(x, op, getfield(dm, :comm)))
function Simulate.allgather(dm::DistributedMesh, xs)
    parts, rank = _allgather(xs, getfield(dm, :comm)), MPI.Comm_rank(getfield(dm, :comm))
    reduce(vcat, parts), sum(length, view(parts, 1:rank); init=0) .+ eachindex(xs)
end
Simulate.rank_broadcast(dm::DistributedMesh, x, root) = MPI.bcast(x, getfield(dm, :comm); root=root - 1)
Solve.n_owned_cells(dm::DistributedMesh) = getfield(dm, :partition).n_owned

# the driver's stop flags: one all-reduce per step, so every rank takes the same branch
Driver.combine_flags(dm::DistributedMesh, mask::UInt8) =
    (ALLREDUCE_COUNT[] += 1; MPI.Allreduce(mask, |, getfield(dm, :comm)))
Driver.n_ranks(dm::DistributedMesh) = MPI.Comm_size(getfield(dm, :comm))
Driver._dims(dm::DistributedMesh) = Driver._dims(getfield(dm, :mesh))
Solve.global_cell_index(dm::DistributedMesh, i) = getfield(dm, :orig_cells)[i]

# global_max seam: Courant dt must be identical on every rank
Solve.global_max(v, dm::DistributedMesh) =
    (ALLREDUCE_COUNT[] += 1; MPI.Allreduce(v, max, getfield(dm, :comm)))
Mesh._mesh_dim(dm::DistributedMesh) = _mesh_dim(getfield(dm, :mesh))
Mesh.n_components(dm::DistributedMesh) = n_components(getfield(dm, :mesh))
# bounding box over all ranks; a rank's local box (owned and ghost cells) is only part of it
function bounding_box(dm::DistributedMesh)
    pmin, pmax = bounding_box(getfield(dm, :mesh))
    comm = getfield(dm, :comm)
    return typeof(pmin)(MPI.Allreduce(Vector(pmin), min, comm)),
           typeof(pmax)(MPI.Allreduce(Vector(pmax), max, comm))
end

# owned cells only; a face to a ghost counts half on each rank. Node counts are not reduced
# (nodes have no global ids), so `nodes` is `missing`. Prints on rank 0.
function Mesh._checked_report(dm::DistributedMesh)
    m = _host_mesh(getfield(dm, :mesh))
    comm, n = getfield(dm, :comm), getfield(dm, :partition).n_owned
    q = _mesh_quality(m; ncells=n, owned=c -> c <= n)
    red(x, op) = MPI.Allreduce(x, op, comm)
    q = (; min_vol=red(q.min_vol, min), max_vol=red(q.max_vol, max), max_angle=red(q.max_angle, max),
        sum_angle=red(q.sum_angle, +), sum_area=red(q.sum_area, +), max_skew=red(q.max_skew, max),
        max_ar=red(q.max_ar, max))
    nb = total_boundary_faces(m)
    internal = sum((Int(c1 <= n) + Int(c2 <= n)) for (c1, c2) ∈ m.face_ownerCells[nb+1:end]; init=0)
    patches = [b.name => red(count(f -> m.boundary_cellsID[f] <= n, b.IDs_range), +)
        for b ∈ get_boundaries(m.boundaries)]
    report = _mesh_report(m, q; cells=red(n, +), faces=red(internal, +) ÷ 2 + sum(last, patches; init=0),
        nodes=missing, bbox=bounding_box(dm), patches)
    report, MPI.Comm_rank(comm) == 0
end

# MeshWave wall distance: a cell touching a wall node needs every wall face through that node,
# and some belong to other ranks. A node shared between ranks lies on a processor face of each
# rank that holds a cell around it (the cells around a node connect through faces containing
# it), so each rank sends its wall faces that touch a processor-face node, packed as
# [n_nodes, centre, node coordinates...], to all ranks.
function Calculate.remote_wall_faces(dm::DistributedMesh, wall_faces)
    TF = float_type(dm)
    comm = getfield(dm, :comm)
    face_centre = Array(dm.face_centre)
    face_nodes_range = Array(dm.face_nodes_range)
    face_nodes = Array(dm.face_nodes)
    node_coords = Array(dm.node_coords)
    shared = Set{Int}()
    for pp ∈ getfield(dm, :procs), fID ∈ pp.faces
        union!(shared, face_nodes[face_nodes_range[fID]])
    end
    send = TF[]
    for fID ∈ wall_faces
        ids = face_nodes[face_nodes_range[fID]]
        any(∈(shared), ids) || continue
        push!(send, length(ids))
        append!(send, face_centre[fID])
        foreach(n -> append!(send, node_coords[n]), ids)
    end
    counts = MPI.Allgather(Int32(length(send)), comm)
    recv = Vector{TF}(undef, sum(counts))
    MPI.Allgatherv!(send, MPI.VBuffer(recv, counts), comm)
    V = eltype(node_coords)
    faces = Tuple{V,Vector{V}}[]
    k = 1
    while k <= length(recv)
        nn = Int(recv[k])
        fc = V(recv[k+1], recv[k+2], recv[k+3])
        pts = [V(recv[k+4+3j], recv[k+5+3j], recv[k+6+3j]) for j ∈ 0:nn-1]
        push!(faces, (fc, pts))
        k += 4 + 3nn
    end
    faces
end
