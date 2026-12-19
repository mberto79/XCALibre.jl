# Distributed: partitioning and partition files on the CPU; on 2-rank MPI halo exchange, decompositions, migration,
# refusals, one SIMPLE run (rank-invariant residuals, ghosts, halo/all-reduce rounds, allocations, inference), Float32
# and failures on some ranks erroring on all. Release-tier MPI files (GPU ranks, scaling, 3 ranks): test/distributed.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "cases.jl"))
import XCALibre.Distribute as D
import XCALibre.Driver: TimeStepControl, ConvectiveCo, update_time_step!
import XCALibre.Solvers: correct_mass_flux!, SIMPLE_MRF, VOFPISO, FilmPISO, Godunov

rank() = D.MPI.Comm_rank(TB.comm)
nranks() = D.MPI.Comm_size(TB.comm)
barrier() = D.MPI.Barrier(TB.comm)
shared_dir() = D.MPI.bcast(rank() == 0 ? mktempdir() : "", TB.comm; root=0)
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
        dir, dir2, dir3 = shared_dir(), shared_dir(), shared_dir()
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

    # NEW SECTION: support checks
    @testset "unsupported distributed combinations error; serial meshes are not refused" begin
        M = channel_mesh()
        dm = backend_mesh(TB, M)
        phys(fluid, turbulence, energy; domain=dm, time=Transient()) = Physics(; time, fluid, turbulence, energy, domain)
        inc = phys(Fluid{Incompressible}(nu=1e-3), RANS{Laminar}(), Energy{Isothermal}(); time=Steady())
        les = phys(Fluid{Incompressible}(nu=1e-3), LES{Smagorinsky}(), Energy{Isothermal}())
        wc = phys(Fluid{WeaklyCompressible}(nu=1e-3, cp=1005.0, gamma=1.4, Pr=0.7), RANS{Laminar}(), Energy{SensibleEnthalpy}(Tref=288.15); time=Steady())
        gd(turbulence; domain=dm) = phys(Fluid{SupersonicFlow}(nu=1e-5, cp=1005.0, gamma=1.4, Pr=0.7), turbulence, Energy{SensibleEnthalpy}(Tref=0.0); domain)
        # the check of Simulation(region, algorithm), before setup
        check(A, m) = XCALibre.Driver._check_support(A, XCALibre.Driver.Region(:main, m.domain, Clock(), (;), nothing, m), false)
        @test all(isnothing, (check(SIMPLE, inc), check(SIMPLEC, inc), check(PISO, inc), check(Godunov, gd(RANS{Laminar}())),
            check(Godunov, gd(RANS{KOmegaSST}(walls=(:bottom,))))))
        @testset "$A refused" for (A, m) ∈ ((CSIMPLE, inc), (CPISO, inc), (SIMPLE_MRF, inc), (VOFPISO, inc), (FilmPISO, inc),
                (PISO, les), (SIMPLE, wc), (Godunov, gd(LES{Smagorinsky}())), (Godunov, gd(LES{WALE}())), (CSIMPLE, gd(RANS{Laminar}())))
            @test_throws ArgumentError check(A, m)
        end
        # the message names what is missing
        @test all(s -> occursin(s, errmsg(() -> check(CSIMPLE, les))), ("CSIMPLE", "Smagorinsky"))
        @test all(s -> occursin(s, errmsg(() -> check(CSIMPLE, wc))), ("WeaklyCompressible", "SensibleEnthalpy"))
        serial = phys(Fluid{Incompressible}(nu=1e-3), RANS{Laminar}(), Energy{Isothermal}(); domain=M, time=Steady())
        @test check(CSIMPLE, serial) === nothing && check(Godunov, serial) === nothing
    end

    # NEW SECTION: SIMPLE on the ranks against the serial run
    const N = 4
    const REF = let sim = run!(Simulation(incompressible(SERIAL; iterations=N)[1:2]...)), m = sim.region.domain
        (U=host_cells(SERIAL, m, sim[:U]), p=host_cells(SERIAL, m, sim[:p]),
            residuals=Dict(k => s.initial_residual for (k, s) ∈ sim.log.series),
            final=Dict(k => s.final_residual for (k, s) ∈ sim.log.series))
    end
    flow_close(m, model; rtol=1e-6) = maxdiff(host_cells(TB, m, model.momentum.U), REF.U) <= rtol*scale(REF.U) &&
        maxdiff(host_cells(TB, m, model.momentum.p), REF.p) <= rtol*scale(REF.p)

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
        model, config, _ = incompressible(TB; iterations=N, dmesh=dm)
        run!(Simulation(model, config))
        @test flow_close(dm, model) && check_ghosts(dm, model.momentum.p) == 0
        r = try repartition(dm0) catch e e end
        @test r isa Exception ? r isa ErrorException && occursin("ptscotch", r.msg) :
            D.MPI.Allreduce(r.partition.n_owned, +, TB.comm) == length(M.cells) &&
            maximum(D.MPI.Allgather(r.partition.n_owned, TB.comm)) <= 1.1*length(M.cells)/nranks()
    end

    alloc(f) = (f(); @allocated f())
    ksp_state(eqn) = (s = eqn.seam.solver; L = Main.PETSc.LibPETSc;
        (Int(L.KSPGetConvergedReason(s.petsclib, s.ksp)), Int(L.KSPGetIterationNumber(s.petsclib, s.ksp))))

    @testset "SIMPLE: residuals rank-invariant, ghosts, exchange rounds, hot-path allocations and inference" begin
        model, config, _ = incompressible(TB; iterations=N)
        m = model.domain
        sim = start_run!(Simulation(model, config))
        step!(sim)
        h0, a0 = D.HALO_COUNT[], D.ALLREDUCE_COUNT[]
        foreach(_ -> step!(sim), 2:N)
        rounds = ((D.HALO_COUNT[] - h0) ÷ (N - 1), (D.ALLREDUCE_COUNT[] - a0) ÷ (N - 1))
        finish!(sim)
        # Jacobi is partition-invariant: the residual histories are the serial ones
        @test all(k -> isapprox(sim.log.series[k].initial_residual, REF.residuals[k]; rtol=1e-6), keys(REF.residuals))
        # final residuals too, taken with each component's own matrix and its solution's ghosts: round-off sized after
        # these tight solves (1e-14 to 1e-9, serial to 1e-3); stale ghosts gave 1e-4 to 1e-1
        @test all(k -> isapprox(sim.log.series[k].final_residual, REF.final[k]; rtol=1e-2), keys(REF.final))
        @test flow_close(m, model)
        (; ∇p, U_eqn, p_eqn, mdotf) = sim.algorithm
        cfg = sim.algorithm.config
        (; U, p) = model.momentum
        @test all(f -> check_ghosts(m, f) == 0, (U, p, ∇p.result))
        # ∇U (one width-9 message), Ux and Uy after their solves (each final residual reads its ghosts), rD with Hv,
        # ∇p of the Corrected() pass (the equation's own, the caller may not have primed it), p after its solve, p after
        # relaxation, ∇p; all-reduces: U's residuals, p's and the driver's stop flags. A new round is a regression.
        @test rounds == (8, 3)
        # budgets ~2x measured on 2 ranks, 4 threads (halo 384, U 14.8k, p 5.9k, flux 1.6k, Courant 272 bytes);
        # halo and solve terms scale per neighbour
        np = max(1, length(m.procs))
        dtc = TimeStepControl((ConvectiveCo(),), model, cfg)
        a = (halo=alloc(() -> exchange!(m, U)), U=alloc(() -> solve!(U_eqn, -∇p)), p=alloc(() -> solve!(p_eqn)),
            flux=alloc(() -> correct_mass_flux!(mdotf, p_eqn, cfg)),
            courant=alloc(() -> update_time_step!(dtc, model, cfg, 2)))
        rank() == 0 && println("PERF ranks=$(nranks()) threads=$(Threads.nthreads()) rounds=$rounds ", a)
        # the measured solves did Krylov work
        @test all(s -> s[1] > 0 && s[2] > 0, (ksp_state(U_eqn), ksp_state(p_eqn)))
        @test a.halo <= 768np && a.U <= 24_576 + 6_144np && a.p <= 8_192 + 4_096np
        @test a.flux <= 3_072 && a.courant <= 512
        @test (@inferred solve!(U_eqn, -∇p)) isa NTuple{_mesh_dim(model.domain),SolveStats{Float64}} && (@inferred solve!(p_eqn)) isa SolveStats{Float64}
        @test (@inferred update_time_step!(dtc, model, cfg, 2)) isa TimeStepControl
    end

    # NEW SECTION: Float32 mesh (Float32 PETSc library)
    @testset "Float32 mesh: ghosts exact, SIMPLE close to Float64 serial" begin
        model, config, _ = incompressible(TB; iterations=N, mesh=channel_mesh(float_type=Float32))
        m = model.domain
        q = ScalarField(m)
        q.values[owned(m)] .= Float32.(m.orig_cells[owned(m)])
        q.values[m.partition.n_owned+1:end] .= NaN32
        exchange!(m, q)
        @test eltype(q.values) === Float32 && q.values == Float32.(m.orig_cells)
        run!(Simulation(model, config))
        @test eltype(model.momentum.U.x.values) === Float32 && flow_close(m, model; rtol=5e-3)
    end

    # NEW SECTION: failures (last: a rank left in a collective hangs the file)
    fails_everywhere(f) = (t = try (f(); false) catch; true end; barrier(); t)
    with_runtime(c; kw...) = Configuration(solvers=c.solvers, schemes=c.schemes, hardware=c.hardware, boundaries=c.boundaries,
        runtime=Runtime(; time_step=1, kw...))

    @testset "a failure on some ranks errors on every rank" begin
        comm, last = TB.comm, nranks() - 1
        dir = shared_dir()
        @test fails_everywhere(() -> distribute(() -> error("reader failed"); comm))
        @test fails_everywhere(() -> distribute(() -> error("reader failed"); dir=joinpath(dir, "p"), comm))
        @test fails_everywhere(() -> distribute(rank() == 0 ? :not_a_mesh : nothing; comm))
        rank() == 0 && (partition_mesh(channel_mesh(), nranks(); dir); rm(joinpath(dir, "rank_$last.xdm")))
        barrier()
        @test fails_everywhere(() -> distribute(dir; comm))
        cd(shared_dir()) do
            model, config, _ = channel_3d(TB; iterations=2)
            run!(Simulation(model, with_runtime(config; iterations=2, write_interval=2); output=OpenFOAM()))
            barrier()
            proc = joinpath(pwd(), "results", "processor$last")
            rank() == last && rm(joinpath(proc, "2", "U"))
            barrier()
            @test fails_everywhere(() -> run!(Simulation(channel_3d(TB; iterations=3)[1:2]...; restart=2)))
            poly = joinpath(proc, "constant", "polyMesh")
            addr = joinpath(poly, "cellProcAddressing")
            if rank() == last
                mv(addr, addr * ".orig")
                open(addr, "w") do io # one cell short of the mesh it sits beside
                    write(io, D._foam_header("labelList", "constant/polyMesh", "cellProcAddressing"))
                    D._bin_list(io, Int32.(0:model.domain.partition.n_owned-2))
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
