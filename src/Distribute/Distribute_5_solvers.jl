export DistributedEqn

# serial ModelEquation on the rank-local mesh plus its distributed solver, mesh and Partition; the
# reference cell's local id is cached at construction, 0 when another rank owns it
struct DistributedEqn{E<:ModelEquation,S<:AbstractDistributedSolver,M<:DistributedMesh,P<:Partition,T,D}
    eqn::E
    solver::S
    mesh::M
    partition::P
    ref_cell::Int
    ref_lid::Int
    red::Vector{T}            # local (num, den) of the initial and final residual per component, all-reduced in one call
    diagonals::D              # a vector's owned diagonal per component (Stash), for its final residual after the last solve
end
function DistributedEqn(eqn, solver, dmesh::DistributedMesh)
    p, nzval, n = getfield(dmesh, :partition), _nzval(_A(eqn)), _n_components(eqn, dmesh)
    at = eqn.equation.diag_nz[1:p.n_owned]
    diagonals = n == 1 ? nothing : ntuple(_ -> Stash(at; like=nzval), n)
    DistributedEqn(eqn, solver, dmesh, p, 1, _ref_local(dmesh, 1), zeros(eltype(nzval), 4n), diagonals)
end

_n_components(::ModelEquation{<:VectorModel}, dmesh) = n_components(dmesh) # solved components
_n_components(_, dmesh) = 1

# local id of an original global cell id on this rank's owned block, 0 when not owned
function _ref_local(dm::DistributedMesh, cellID)
    n = getfield(dm, :partition).n_owned
    lid = findfirst(==(cellID), view(getfield(dm, :orig_cells), 1:n))
    lid === nothing ? 0 : Int(lid)
end

_comm(deqn::DistributedEqn) = getfield(deqn.mesh, :comm)

# seam method: below-API distributed layer. wrap_eqn builds the DistributedEqn; an Equation
# assembles its raw eqn but solves through the wrapper
function Solve.wrap_eqn(eqn, dmesh::DistributedMesh, setup;
        petsc_options="", label="")
    solver = _distributed_solver(setup.precision, eqn, dmesh, setup; petsc_options, label)
    DistributedEqn(eqn, solver, dmesh)
end

# bound-equation seams: PETSc preconditions and keeps its workspace; each solve returns its local residual
# sums, reduced after the last component with one all-reduce
Equations._with_solver(::DistributedMesh, eqn, solver, preconditioner, unknown, region) = eqn

Equations._component_solve!(deqn::DistributedEqn, e, φ, dir) = _solve_local!(deqn, φ, dir)
Equations._finish_components(deqn::DistributedEqn, e, results) =
    _finish!(deqn, e.unknown, ntuple(k -> (XDir(), YDir(), ZDir())[k], length(results)), results)

Solve.solve_system!(mesh, deqn::DistributedEqn, setup, result, component; kw...) =
    only(_finish!(deqn, result, (component,), (_solve_local!(deqn, result, component; kw...),)))

_slot(::Nothing) = 1
_slot(dir) = dir.value

# the initial residual on x₀, whose ghosts are current; the components differ in their diagonal only, kept for later
function _solve_local!(deqn, φ, component; kw...)
    r0 = _local_residual!(deqn, component)
    iterations, converged = _solve_owned!(deqn, φ, component; kw...)
    _keep_diagonal!(deqn, _slot(component))
    r0, iterations, converged
end

# one exchange, each final residual with its component's diagonal, one all-reduce; the last diagonal stays
function _finish!(deqn, φ, components, results)
    exchange!(deqn.mesh, φ)
    red = deqn.red # scratch of this call
    for (k, c) ∈ enumerate(components)
        _restore_diagonal!(deqn, _slot(c))
        (red[4k - 3], red[4k - 2]), (red[4k - 1], red[4k]) = results[k][1], _local_residual!(deqn, c)
    end
    _allreduce!(deqn)
    ntuple(k -> (Solve._scaled_residual(red[4k - 3], red[4k - 2]), Solve._scaled_residual(red[4k - 1], red[4k]),
        results[k][2], results[k][3]), length(results))
end

# one component's matrix is the others' but for the diagonal
_keep_diagonal!(deqn, k) = isnothing(deqn.diagonals) || stash!(deqn.diagonals[k], _nzval(_A(deqn.eqn)))
_restore_diagonal!(deqn, k) = isnothing(deqn.diagonals) || unstash!(deqn.diagonals[k], _nzval(_A(deqn.eqn)))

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
    GC.@preserve g begin # PETSc borrows it
        passemble!(deqn.solver, _nzval(_A(deqn.eqn)), g)
        psolve_transpose!(deqn.solver, λ.values)
    end
    exchange!(mesh, λ)
    NaN, NaN, piterations(deqn.solver), pconverged(deqn.solver)
end

# all-reduces issued by the solver seams since load; budgeted per iteration in test/gate/distributed.jl
const ALLREDUCE_COUNT = Ref(0)

# owned rows only (ghost CSR rows are garbage by design); identical value on every rank
function Solve.residual(deqn::DistributedEqn, component)
    red = deqn.red
    fill!(red, zero(eltype(red)))
    red[1], red[2] = _local_residual!(deqn, component)
    _allreduce!(deqn)
    Solve._scaled_residual(red[1], red[2])
end

function _local_residual!(deqn::DistributedEqn, component)
    eqn = deqn.eqn
    (; A, R, Fx, diag_nz) = eqn.equation
    b = _b(eqn, component)
    values = get_values(get_phi(eqn), component)
    n = deqn.partition.n_owned
    launch!(Solve._scaled_residual!, n, R, Fx, _rowptr(A), _colval(A), _nzval(A), diag_nz, values, b)
    _local_sums(deqn, R, Fx)
end

_local_sums(deqn, R, Fx) = (n = deqn.partition.n_owned; sum2(abs, identity, view(R, 1:n), view(Fx, 1:n)))

_allreduce!(deqn) = (ALLREDUCE_COUNT[] += 1; MPI.Allreduce!(deqn.red, +, _comm(deqn)); nothing)

# `cellID` is an original global cell id; only the owning rank edits its row
function Solve.setReference!(deqn::DistributedEqn, pRef, cellID)
    pRef === nothing && return nothing
    lid = cellID == deqn.ref_cell ? deqn.ref_lid : _ref_local(deqn.mesh, cellID)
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
