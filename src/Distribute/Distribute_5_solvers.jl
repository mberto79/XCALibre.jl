export DistributedEqn

# serial ModelEquation on the rank-local mesh plus its distributed solver, mesh and Partition; the
# reference cell's local id is cached at construction, 0 when another rank owns it
struct DistributedEqn{E<:ModelEquation,S<:AbstractDistributedSolver,M<:DistributedMesh,P<:Partition,T}
    eqn::E
    solver::S
    mesh::M
    partition::P
    ref_cell::Int
    ref_lid::Int
    red::Vector{T}            # local (num, den) of the initial and final residual per component, all-reduced in one call
end
DistributedEqn(eqn, solver, dmesh::DistributedMesh) = DistributedEqn(eqn, solver, dmesh, getfield(dmesh, :partition), 1,
    _ref_local(dmesh, 1), zeros(eltype(_nzval(_A(eqn))), 4 * _n_components(eqn, dmesh)))

_n_components(::ModelEquation{<:VectorModel}, dmesh) = _mesh_dim(dmesh) # solved components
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
function Solve.wrap_eqn(eqn, dmesh::DistributedMesh, setup, config;
        petsc_options="", label="")
    solver = _distributed_solver(setup.precision, eqn, dmesh, setup, config; petsc_options, label)
    DistributedEqn(eqn, solver, dmesh)
end

# bound-equation seams: PETSc preconditions and keeps its workspace; each solve returns its local residual
# sums, reduced after the last component with one all-reduce
Equations._with_solver(::DistributedMesh, eqn, solver, preconditioner, unknown) = eqn

Equations._component_solve!(deqn::DistributedEqn, e, φ, dir) = _solve_local!(deqn, φ, dir)
Equations._finish_components(deqn::DistributedEqn, e, results) = _reduce_residuals!(deqn, results)

Solve.solve_system!(mesh, deqn::DistributedEqn, setup, result, component, config) =
    only(_reduce_residuals!(deqn, (_solve_local!(deqn, result, component),)))

# the initial residual is taken on x₀, whose ghosts are current (fields are kept synced between solves);
# the final one needs the solution's ghosts, and this component's matrix, which the next one overwrites
function _solve_local!(deqn, φ, component)
    r0 = _local_residual!(deqn, component)
    iterations, converged = _solve_owned!(deqn, φ, component)
    exchange!(deqn.mesh, φ)
    r0, _local_residual!(deqn, component), iterations, converged
end

function _reduce_residuals!(deqn, results)
    red = deqn.red # scratch of this call
    for k ∈ eachindex(results)
        (red[4k - 3], red[4k - 2]), (red[4k - 1], red[4k]) = results[k][1], results[k][2]
    end
    _allreduce!(deqn)
    ntuple(k -> (Solve._scaled_residual(red[4k - 3], red[4k - 2]), Solve._scaled_residual(red[4k - 1], red[4k]), results[k][3], results[k][4]),
        length(results))
end

# (iterations, converged) of the solve
_solve_owned!(deqn, result, component) = begin
    passemble!(deqn.solver, deqn.eqn, deqn.partition; component)
    psolve!(deqn.solver, result.values)
    piterations(deqn.solver), pconverged(deqn.solver)
end

# all-reduces issued by the solver seams since load; budgeted per iteration in test/gate/distributed.jl
const ALLREDUCE_COUNT = Ref(0)

# owned rows only (ghost CSR rows are garbage by design); identical value on every rank
function Solve.residual(deqn::DistributedEqn, component, config)
    red = deqn.red
    fill!(red, zero(eltype(red)))
    red[1], red[2] = _local_residual!(deqn, component)
    _allreduce!(deqn)
    Solve._scaled_residual(red[1], red[2])
end

function _local_residual!(deqn::DistributedEqn, component)
    eqn = deqn.eqn
    (; A, R, Fx) = eqn.equation
    b = _b(eqn, component)
    values = get_values(get_phi(eqn), component)
    n = deqn.partition.n_owned
    launch!(Solve._scaled_residual!, n, R, Fx, _rowptr(A), _colval(A), _nzval(A), values, b)
    _local_sums(deqn, R, Fx)
end

_local_sums(deqn, R, Fx) = (n = deqn.partition.n_owned; sum2(abs, identity, view(R, 1:n), view(Fx, 1:n)))

_allreduce!(deqn) = (ALLREDUCE_COUNT[] += 1; MPI.Allreduce!(deqn.red, +, _comm(deqn)); nothing)

# `cellID` is an original global cell id; only the owning rank edits its row
function Solve.setReference!(deqn::DistributedEqn, pRef, cellID, config)
    pRef === nothing && return nothing
    lid = cellID == deqn.ref_cell ? deqn.ref_lid : _ref_local(deqn.mesh, cellID)
    lid == 0 || setReference!(deqn.eqn, pRef, lid, config)
    nothing
end

# NEW SECTION: reduction + mesh seams (extend the serial identities from Solvers)

Solve.is_distributed_mesh(::DistributedMesh) = true
Solve.is_report_rank(dm::DistributedMesh) = MPI.Comm_rank(getfield(dm, :comm)) == 0
Solve.global_any(flag::Bool, dm::DistributedMesh) =
    (ALLREDUCE_COUNT[] += 1; MPI.Allreduce(Int(flag), max, getfield(dm, :comm)) > 0)

Solve.global_sum(v, dm::DistributedMesh) =
    (ALLREDUCE_COUNT[] += 1; MPI.Allreduce(v, +, getfield(dm, :comm)))

Solve.global_min(v, dm::DistributedMesh) =
    (ALLREDUCE_COUNT[] += 1; MPI.Allreduce(v, min, getfield(dm, :comm)))
Simulate.allreduce(dm::DistributedMesh, op, x) = (ALLREDUCE_COUNT[] += 1; MPI.Allreduce(x, op, getfield(dm, :comm)))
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
# LES Δ scaling dispatches on Mesh2/Mesh3; the local extent normal to Empty patches is the global
# one, since every cell of a one-cell-thick mesh touches both Empty planes
ModelPhysics.delta_scaling(dm::DistributedMesh, BCs) = ModelPhysics.delta_scaling(getfield(dm, :mesh), BCs)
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
    TF = value_type(dm)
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
