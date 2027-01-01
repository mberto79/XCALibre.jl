# Distributed: partitioning and partition files on the CPU; on 2-rank MPI halo exchange, decompositions, migration,
# one SIMPLE run (rank-invariant residuals, ghosts, halo/all-reduce rounds, allocations, inference), Float32
# and failures on some ranks erroring on all. Release-tier MPI files (GPU ranks, scaling, 3 ranks): test/distributed.
include(joinpath(@__DIR__, "common.jl"))
using XCALibre.Distribute: DistributedScalarField, DistributedVectorField, Partition, HaloExchange, halo_exchange!, partition_cells, extract_subdomain,
    check_ghosts, pdot, pnorm, pmean
using XCALibre.Mesh: _mesh_dim
include(joinpath(@__DIR__, "cases.jl"))
import XCALibre.Distribute as D
import XCALibre.Driver: TimeStepControl, ConvectiveCo, update_time_step!

rank() = D.MPI.Comm_rank(TB.comm)
nranks() = D.MPI.Comm_size(TB.comm)
barrier() = D.MPI.Barrier(TB.comm)
fields_eq(a, b) = all(getfield(a, k) == getfield(b, k) for k ∈ fieldnames(typeof(a)))
same_part(a, b) = fields_eq(getfield(a, :partition), getfield(b, :partition)) && a.orig_cells == b.orig_cells &&
    a.orig_faces == b.orig_faces && length(a.procs) == length(b.procs) && all(fields_eq.(a.procs, b.procs)) &&
    typeof(getfield(a, :mesh)) == typeof(getfield(b, :mesh)) && fields_eq(getfield(a, :mesh), getfield(b, :mesh))
owned(dm) = 1:dm.partition.n_owned
errmsg(f) = try (f(); "") catch e sprint(showerror, e) end
lin(x, y, z) = 1.3x + 2.7y - 0.9z + 0.31
const P3 = test_mesh_3d(6, 4, 4; jitter=0.1)

# NEW SECTION: partitioning on the host
if TB.name === :cpu
    @testset "a mesh with fewer cells, or groups of joined cells, than parts stays whole" begin
        mesh = test_mesh_2d(4, 1)
        @test all(pairs -> partition_cells(mesh, 5 - length(pairs); cell_pairs=pairs) == ones(4), (Tuple{Int,Int}[], [(1, 4), (2, 3)]))
    end

    @testset "partition_cells and extract_subdomain: $nparts parts" for nparts ∈ (1, 3)
        mesh = P3
        ncells, nb = length(mesh.cells), length(mesh.boundary_cellsID)
        parts = partition_cells(mesh, nparts)
        dms = [extract_subdomain(mesh, parts, r) for r ∈ 1:nparts]
        @test sort!(reduce(vcat, [dm.orig_cells[owned(dm)] for dm ∈ dms])) == 1:ncells
        @test sort!(reduce(vcat, [dm.partition.local_to_global[owned(dm)] for dm ∈ dms])) == 1:ncells
        @test all(dms) do dm
            p = dm.partition
            p.local_to_global[owned(dm)] == p.row_start:p.row_end && all(==(p.rank), p.owner[owned(dm)]) &&
                all(!=(p.rank), p.owner[p.n_owned+1:end])
        end
        @test sum(dm -> sum(i -> dm.mesh.cells[i].volume, owned(dm)), dms) ≈ sum(c -> c.volume, mesh.cells) rtol=1e-12
        # ghost cells and every face copy the serial geometry verbatim
        @test all(dm -> all(i -> (c = dm.mesh.cells[i]; g = mesh.cells[dm.orig_cells[i]]; c.centre == g.centre && c.volume == g.volume),
            dm.partition.n_owned+1:length(dm.mesh.cells)), dms)
        @test all(dm -> all(((lf, f),) -> (g = mesh.faces[dm.orig_faces[lf]]; f.centre == g.centre && f.normal == g.normal &&
            f.e == g.e && f.area == g.area && f.delta == g.delta && f.weight == g.weight), enumerate(dm.mesh.faces)), dms)
        @test all(((pi, b),) -> all(dm -> dm.mesh.boundaries[pi].name == b.name, dms) &&
            sum(dm -> length(dm.mesh.boundaries[pi].IDs_range), dms) == length(b.IDs_range), enumerate(mesh.boundaries))
        # boundary faces come first, owned by one owned cell
        @test all(dm -> all(f -> (o = dm.mesh.faces[f].ownerCells; o[1] == o[2] == dm.mesh.boundary_cellsID[f] <= dm.partition.n_owned),
            eachindex(dm.mesh.boundary_cellsID)), dms)
        # boundary and interior faces on one rank, processor faces on exactly two
        count = zeros(Int, length(mesh.faces))
        foreach(dm -> foreach(f -> count[f] += 1, dm.orig_faces), dms)
        @test all(f -> (o = mesh.faces[f].ownerCells; count[f] == (f <= nb || parts[o[1]] == parts[o[2]] ? 1 : 2)), eachindex(count))
        # processor patches pair up: same faces, sends of one side are the receives of the other
        @test all(enumerate(dms)) do (r, dm)
            all(dm.procs) do pp
                q = dms[pp.neighbour+1]
                qq = q.procs[findfirst(x -> x.neighbour == r - 1, q.procs)]
                sort(dm.orig_faces[pp.faces]) == sort(q.orig_faces[qq.faces]) &&
                    q.orig_cells[qq.send_cells] == dm.orig_cells[pp.recv_ghosts] && dm.orig_cells[pp.send_cells] == q.orig_cells[qq.recv_ghosts]
            end && sum(pp -> length(pp.recv_ghosts), dm.procs; init=0) == dm.partition.n_ghost
        end
        # owned cells keep the serial face order, neighbours and orientation
        @test all(dms) do dm
            lm = dm.mesh
            all(owned(dm)) do i
                g = mesh.cells[dm.orig_cells[i]]
                rl, rg = lm.cells[i].faces_range, g.faces_range
                length(rl) == length(rg) && dm.orig_faces[lm.cell_faces[rl]] == mesh.cell_faces[rg] &&
                    lm.cell_nsign[rl] == mesh.cell_nsign[rg] && dm.orig_cells[lm.cell_neighbours[rl]] == mesh.cell_neighbours[rg]
            end && all(f -> all(o -> 1 <= o <= length(lm.cells), f.ownerCells), lm.faces)
        end
        @test all(dm -> length(ScalarField(dm).values) == length(dm.mesh.cells), dms) && occursin("DistributedMesh", sprint(show, dms[1]))
        nparts == 1 && @test dms[1].partition.n_ghost == 0 && isempty(dms[1].procs) &&
            map(k -> length(getproperty(dms[1].mesh, k)), (:cells, :faces, :nodes)) == map(k -> length(getproperty(mesh, k)), (:cells, :faces, :nodes))
    end

    @testset "partition files: format, kind and rank count checked at load; exact round trips" begin
        M = channel_mesh()
        dir, bad = mktempdir(), mktempdir()
        partition_mesh(M, 2; dir)
        part0 = joinpath(dir, "rank_0.xdm")
        info = mesh_info(part0)
        @test info.kind == :partitioned && info.nranks == 2 && info.rank == 0 && info.mesh == Mesh2 && info.TI == Int32 &&
            info.TF == Float64 && info.n_owned == first(D.decompose(M, 2)).partition.n_owned
        @test D._part_header_ok(part0, 2) && !D._part_header_ok(part0, 3)
        bytes = read(part0)
        off = length(D._XDM_MAGIC) + 8*(findfirst(==(:format), D._XDM_KEYS) - 1)
        bytes[off+1:off+8] = reinterpret(UInt8, [Int64(D._XDM_FORMAT - 1)])
        old = joinpath(bad, "rank_0.xdm")
        write(old, bytes)
        @test !D._part_header_ok(old, 2) && !D._parts_match(bad, 1)
        @test occursin("regenerate with partition_mesh", errmsg(() -> D._read_part_file(old, 2)))
        @test occursin("mpiexec -n 2", errmsg(() -> D._read_part_file(part0, 3)))
        @test occursin("distribute(dir) under mpiexec -n 2", errmsg(() -> D._read_mesh_file(part0)))
        # serial kind: exact round trip; the part loader refuses it naming the right call
        for (name, m) ∈ (("2d", M), ("3d", P3))
            path = D._write_mesh_file(joinpath(bad, "$name.xdm"), m)
            back = D._read_mesh_file(path)
            @test mesh_info(path).kind == :serial && mesh_info(path).n_ghost == 0 && typeof(back) == typeof(m) && fields_eq(back, m)
            @test occursin("partition_mesh(mesh, nranks; dir)", errmsg(() -> D._read_part_file(path, 1)))
        end
        @test all(dm -> same_part(D._read_part_file(D._write_xdm(joinpath(bad, "p.xdm"), getfield(dm, :mesh), dm), 3), dm), D.decompose(P3, 3))
        # global ids past typemax(Int32) on an Int32-indexed part survive the file unchanged
        dm = first(D.decompose(P3, 3))
        o = D.GlobalInt(typemax(Int32)) + 1
        p = getfield(dm, :partition)
        big = D.DistributedMesh(getfield(dm, :mesh), Partition(p.rank, p.nranks, p.n_owned, p.n_ghost, p.local_to_global .+ o,
            p.owner, p.row_start + o, p.row_end + o), getfield(dm, :procs), dm.orig_cells .+ o, dm.orig_faces .+ o, D.MPI.COMM_NULL)
        back = D._read_part_file(D._write_xdm(joinpath(bad, "big.xdm"), getfield(big, :mesh), big), 3)
        @test XCALibre.Mesh._get_int(back.mesh) == Int32 && eltype(back.orig_cells) == Int64 && same_part(back, big) &&
            minimum(back.partition.local_to_global) > typemax(Int32)
    end
end

# NEW SECTION: halo exchange and communicators
if TB.name === :mpi
    @testset "halo: ghosts copy owners, reductions equal serial, adjoint, communicator on the mesh" begin
        comm = TB.comm
        dm = backend_mesh(TB, P3)
        n, nloc = dm.partition.n_owned, length(dm.mesh.cells)
        ghosts = n+1:nloc
        centre(i) = dm.mesh.cells[i].centre
        phi = DistributedScalarField(dm; comm)
        initialise!(dm, phi, lin)
        phi.field.values[ghosts] .= NaN
        exchange!(phi)
        @test all(i -> phi.field[i] === lin(centre(i)...), ghosts)
        before = copy(phi.field.values)
        exchange!(phi)
        @test phi.field.values == before
        U = DistributedVectorField(dm; comm)
        foreach(i -> (c = centre(i); U.field[i] = SVector(c[1], 2c[2], -c[3])), 1:n)
        exchange!(U)
        @test all(i -> (c = centre(i); U.field[i] == SVector(c[1], 2c[2], -c[3])), ghosts)
        # reductions over owned entries
        v = [lin(c.centre...) for c ∈ P3.cells]
        psi = DistributedScalarField(dm; comm)
        psi.field.values .= 2 .* phi.field.values
        @test pnorm(phi) ≈ norm(v) rtol=1e-14
        @test pdot(phi, psi) ≈ 2sum(abs2, v) rtol=1e-14
        @test pmean(phi) ≈ sum(v)/length(v) rtol=1e-14
        @test (@inferred pnorm(phi)) isa Float64 && (@inferred pdot(phi, psi)) isa Float64 && (@inferred pmean(phi)) isa Float64
        # ⟨v, Hx⟩ == ⟨Hᵀv, x⟩ globally
        H = HaloExchange(dm, 1; comm)
        x, w = ScalarField(dm), ScalarField(dm)
        x.values .= sin.((1:nloc) .+ 7rank())
        w.values .= cos.((1:nloc) .+ 3rank())
        hx = ScalarField(dm)
        hx.values .= x.values
        halo_exchange!(hx, H)
        lhs = D.MPI.Allreduce(dot(w.values, hx.values), +, comm)
        D.halo_exchange_adjoint!(w, H)
        @test all(iszero, w.values[ghosts])
        @test D.MPI.Allreduce(dot(w.values, x.values), +, comm) ≈ lhs rtol=1e-12

        # a duplicated communicator gives the same ghosts; nothing reads COMM_WORLD by name
        comm2 = D.MPI.Comm_dup(comm)
        dm2 = distribute(rank() == 0 ? P3 : nothing; comm=comm2)
        a, b = ScalarField(dm), ScalarField(dm2)
        foreach(i -> (a[i] = b[i] = lin(centre(i)...)), 1:n)
        a.values[ghosts] .= NaN; b.values[ghosts] .= NaN
        exchange!(dm, a); exchange!(dm2, b)
        @test dm2.comm == comm2 && dm2.halos[1].comm == comm2 && dm2.orig_cells == dm.orig_cells && b.values == a.values
        @test XCALibre.Solve.global_max(Float64(rank() + 1), dm2) == nranks()
        @test XCALibre.Solve.is_report_rank(dm2) == (rank() == 0) && (gather(b, dm2) === nothing) == (rank() != 0)
        # each rank alone: reductions over the sub-communicator, not the world
        sub = D.MPI.Comm_split(comm, rank(), 0)
        dm1 = distribute(P3; comm=sub)
        q = DistributedScalarField(dm1; comm=sub)
        initialise!(dm1, q, lin)
        @test dm1.comm == sub && dm1.partition.n_ghost == 0
        @test pmean(q) ≈ sum(v)/length(v) rtol=1e-14
        @test XCALibre.Solve.global_max(Float64(rank()), dm1) == rank()
        D.MPI.free(sub)
    end

    # NEW SECTION: offline, reader and keyed decompositions
    @testset "offline, reader and keyed decompositions equal online" begin
        comm, M, M2 = TB.comm, channel_mesh(), test_mesh_2d(8, 8)
        on = backend_mesh(TB, M)
        dir, dir2, dir3 = shared_dir(TB), shared_dir(TB), shared_dir(TB)
        rank() == 0 && (partition_mesh(M, nranks(); dir); partition_mesh(M, nranks() + 1; dir=dir2))
        barrier()
        off = distribute(dir; comm)
        @test same_part(off, on) && off.comm == comm
        @test all(k -> getproperty(off.mesh, k) isa XCALibre.Mesh.ElementArrays, (:cells, :faces, :nodes))
        # only rank 0 reads; parts left by another rank count are replaced, then reused without reading
        reads = Ref(0)
        uni = distribute(; dir=dir2, comm) do
            reads[] += 1
            M
        end
        @test reads[] == (rank() == 0) && uni.partition.nranks == nranks() && same_part(uni, on)
        reads[] = 0
        distribute(() -> (reads[] += 1; M); dir=dir2, comm)
        @test reads[] == 0
        # a key names the mesh: the same key reuses, another key repartitions
        keyed(key, m) = distribute(() -> (reads[] += 1; m); dir=dir3, key, comm)
        a, a2, b = keyed(:a, M), keyed(:a, M), keyed(:b, M2)
        @test reads[] == 2(rank() == 0) && same_part(a2, a) && same_part(b, backend_mesh(TB, M2))
        # parts of two decompositions mixed in one directory are refused at load on every rank
        if rank() == 0
            partition_mesh(M, nranks(); dir=dir3)
            partition_mesh(M2, nranks(); dir=dir2)
            cp(joinpath(dir2, "rank_0.xdm"), joinpath(dir3, "rank_0.xdm"); force=true)
        end
        barrier()
        @test occursin("different meshes", errmsg(() -> distribute(dir3; comm)))
    end

    # NEW SECTION: SIMPLE on the ranks against the serial run
    const N = 4
    const REF = let sim = run!(bound(incompressible(SERIAL; iterations=N))), m = sim.region.domain
        (U=host_cells(SERIAL, m, sim[:U]), p=host_cells(SERIAL, m, sim[:p]),
            residuals=Dict(k => s.initial_residual for (k, s) ∈ sim.log.series),
            final=Dict(k => s.final_residual for (k, s) ∈ sim.log.series))
    end
    flow_close(m, sim; rtol=1e-6) = maxdiff(host_cells(TB, m, sim[:U]), REF.U) <= rtol*scale(REF.U) &&
        maxdiff(host_cells(TB, m, sim[:p]), REF.p) <= rtol*scale(REF.p)

    @testset "migration equals extraction and solves like serial; repartition balances or names its build need" begin
        M = channel_mesh()
        order = sortperm([c.centre[1] for c ∈ M.cells])
        slabs = zeros(Int, length(order))
        foreach(((i, c),) -> slabs[c] = 1 + (i - 1)*nranks() ÷ length(order), enumerate(order))
        dm0 = backend_mesh(TB, M)
        dm = D._migrate(dm0, slabs[dm0.orig_cells[owned(dm0)]] .- 1)
        ref = extract_subdomain(M, slabs, rank() + 1; comm=TB.comm)
        @test fields_eq(dm.partition, ref.partition) && dm.orig_cells == ref.orig_cells
        procs(d) = [(q.neighbour, q.send_cells, q.recv_ghosts, length(q.faces)) for q ∈ d.procs]
        @test procs(dm) == procs(ref) && [(c.centre, c.volume) for c ∈ dm.cells] == [(c.centre, c.volume) for c ∈ ref.cells]
        @test [(b.name, length(b.IDs_range)) for b ∈ dm.boundaries] == [(b.name, length(b.IDs_range)) for b ∈ ref.boundaries]
        @test length(dm.faces) == length(ref.faces) && length(dm.nodes) <= length(ref.nodes) &&
            sort([f.area for f ∈ dm.faces]) == sort([f.area for f ∈ ref.faces]) &&
            sort(dm.orig_cells[dm.boundary_cellsID]) == sort(ref.orig_cells[ref.boundary_cellsID])
        sim = run!(bound(incompressible(TB; iterations=N, dmesh=dm)))
        @test flow_close(dm, sim) && check_ghosts(dm, sim[:p]) == 0
        r = try repartition(dm0) catch e e end
        @test r isa Exception ? r isa ErrorException && occursin("ptscotch", r.msg) :
            D.MPI.Allreduce(r.partition.n_owned, +, TB.comm) == length(M.cells) &&
            maximum(D.MPI.Allgather(r.partition.n_owned, TB.comm)) <= 1.1*length(M.cells)/nranks()
    end

    alloc(f) = (f(); @allocated f())

    @testset "SIMPLE: residuals rank-invariant, ghosts, exchange rounds, hot-path allocations and inference" begin
        sim = start_run!(bound(incompressible(TB; iterations=N)))
        m, model, cfg = sim.region.domain, sim.region.models, sim.region.numerics
        step!(sim)
        h0, a0 = D.HALO_COUNT[], D.ALLREDUCE_COUNT[]
        foreach(_ -> step!(sim), 2:N)
        # Bicgstab takes 2 exchanges and 3 all-reduces an iteration, of the components of U together, Cg 1 and 2
        its(name) = sum(maximum(v.iterations[s] for (k, v) ∈ pairs(sim.log.series) if startswith(String(k), name)) for s ∈ 2:N)
        kU, kp = its("U"), its("p")
        rounds = (D.HALO_COUNT[] - h0 - 2kU - kp, D.ALLREDUCE_COUNT[] - a0 - 3kU - 2kp) .÷ (N - 1)
        finish!(sim)
        # Jacobi is partition-invariant: the residual histories are the serial ones
        @test all(k -> isapprox(sim.log.series[k].initial_residual, REF.residuals[k]; rtol=1e-6), keys(REF.residuals))
        # final residuals too, taken with each component's own matrix and its solution's ghosts: round-off sized after
        # these tight solves (1e-14 to 1e-9, serial to 1e-3); stale ghosts gave 1e-4 to 1e-1
        @test all(k -> isapprox(sim.log.series[k].final_residual, REF.final[k]; rtol=1e-2), keys(REF.final))
        @test flow_close(m, sim)
        U, p, flux = sim[:U], sim[:p], FaceScalarField(m)
        U_eqn, p_eqn, ∇p = solved(sim, :U), solved(sim, :p), XCALibre.Maths.gradient(sim.region, p)
        @test all(f -> check_ghosts(m, f) == 0, (U, p, ∇p.result))
        # exchanges ∇U, U, r, H, ∇p of the corrected pass, p, ∇p; all-reduces the residuals before
        # and after and the first direction of U and of p, and the stop flags
        @test rounds == (7, 7)
        # budgets ~2x measured on 2 ranks, 4 threads (halo 320, U 23.5k, p 25.1k, flux 21k for the arguments of its
        # launches, one copy per thread, Courant 176 bytes);
        # halo and solve terms scale per neighbour
        np = max(1, length(m.procs))
        dtc = TimeStepControl((XCALibre.Maths.refresh_reads!(sim.region, ConvectiveCo(sim.region)),), model; dt=sim.region.clock.dt)
        dtc.courant.read = true
        a = (halo=alloc(() -> exchange!(m, U)), U=alloc(() -> solve!(U_eqn, -∇p)), p=alloc(() -> solve!(p_eqn)),
            flux=alloc(() -> add_flux!(flux, p_eqn)),
            courant=alloc(() -> update_time_step!(dtc, model, 2)))
        rank() == 0 && println("PERF ranks=$(nranks()) threads=$(Threads.nthreads()) rounds=$rounds ", a)
        # the measured solves did Krylov work
        @test all(s -> s.iterations > 0, (U_eqn.stats..., p_eqn.stats...))
        @test a.halo <= 768np && a.U <= 24_576 + 6_144np && a.p <= 8_192 + 2_048kp ÷ (N - 1)
        @test a.flux <= 49_152 && a.courant <= 512
        @test (@inferred solve!(U_eqn, -∇p)) isa NTuple{_mesh_dim(m),SolveStats{Float64}} && (@inferred solve!(p_eqn)) isa SolveStats{Float64}
        @test (@inferred update_time_step!(dtc, model, 2)) isa TimeStepControl
    end

    @testset "rotating zone: the group reaches the ghosts, SIMPLE like serial" begin
        ref = run!(bound(mrf(SERIAL; iterations=N)))
        sim = run!(bound(mrf(TB; iterations=N)))
        m, ms = sim.region.domain, ref.region.domain
        @test gather_cells(TB, m, m.cell_group) == ms.cell_group
        @test all(f -> !(f isa Union{ScalarField,VectorField}) || check_ghosts(m, f) == 0, values(sim.region.fields))
        @test maxdiff(host_cells(TB, m, sim[:U]), host_cells(SERIAL, ms, ref[:U])) <= 1e-6*scale(host_cells(SERIAL, ms, ref[:U]))
    end

    # NEW SECTION: Float32 mesh (Float32 PETSc library)
    @testset "Float32 mesh: ghosts exact, SIMPLE close to Float64 serial" begin
        case = incompressible(TB; iterations=N, mesh=channel_mesh(float_type=Float32))
        m = case[1].domain
        q = ScalarField(m)
        q.values[owned(m)] .= Float32.(m.orig_cells[owned(m)])
        q.values[m.partition.n_owned+1:end] .= NaN32
        exchange!(m, q)
        @test eltype(q.values) === Float32 && q.values == Float32.(m.orig_cells)
        sim = run!(bound(case))
        @test eltype(sim[:U].x.values) === Float32 && flow_close(m, sim; rtol=5e-3)
    end

    # NEW SECTION: failures (last: a rank left in a collective hangs the file)
    fails_everywhere(f) = (t = try (f(); false) catch; true end; barrier(); t)

    @testset "a failure on some ranks errors on every rank" begin
        comm, last = TB.comm, nranks() - 1
        dir = shared_dir(TB)
        @test fails_everywhere(() -> distribute(() -> error("reader failed"); comm))
        @test fails_everywhere(() -> distribute(() -> error("reader failed"); dir=joinpath(dir, "p"), comm))
        @test fails_everywhere(() -> distribute(rank() == 0 ? :not_a_mesh : nothing; comm))
        rank() == 0 && (partition_mesh(channel_mesh(), nranks(); dir); rm(joinpath(dir, "rank_$last.xdm")))
        barrier()
        @test fails_everywhere(() -> distribute(dir; comm))
        cd(shared_dir(TB)) do
            case = channel_3d(TB; iterations=2)
            run!(bound(case; output=Output(format=OpenFOAM(), every=Iterations(2))))
            barrier()
            proc = joinpath(pwd(), "results", "processor$last")
            rank() == last && rm(joinpath(proc, "2", "U"))
            barrier()
            @test fails_everywhere(() -> run!(bound(channel_3d(TB; iterations=3); restart=2)))
            poly = joinpath(proc, "constant", "polyMesh")
            addr = joinpath(poly, "cellProcAddressing")
            if rank() == last
                mv(addr, addr * ".orig")
                open(addr, "w") do io # one cell short of the mesh it sits beside
                    write(io, XCALibre.IOFormats._foam_header("labelList", "constant/polyMesh", "cellProcAddressing"))
                    XCALibre.IOFormats._bin_list(io, Int32.(0:case[1].domain.partition.n_owned-2))
                end
            end
            barrier()
            @test fails_everywhere(() -> distribute(FOAMCase(joinpath(pwd(), "results")); comm))
            rank() == last && (mv(addr * ".orig", addr; force=true); rm(joinpath(poly, "faces")))
            barrier()
            @test fails_everywhere(() -> distribute(FOAMCase(joinpath(pwd(), "results")); comm))
        end
    end
end
