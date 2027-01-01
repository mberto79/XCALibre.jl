# GPU gate (local-only, not CI): cavity psimple! on CUDABackend vs serial CPU,
# ranks sharing local GPUs via bind_device!. With a CUDA PETSc (system build) the solve
# runs natively (mpiaijcusparse); without it, run! must hard-error (no host fallback).
using XCALibre, PETSc, MPI, Test, CUDA
using XCALibre.Distribute: HaloExchange, halo_exchange!
using PETSc: LibPETSc

CUDA.functional() || (println("SKIP test_gpu: CUDA not functional"); exit(0))

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)

petsclib = PETSc.petsclibs[findfirst(l -> l.PetscScalar == Float64, PETSc.petsclibs)]
PETSc.initialize(petsclib)
petsc_cuda = Base.get_extension(XCALibre, :XCALibrePETScExt)._petsc_has_pkg(petsclib, "cuda")
rank == 0 && println("PETSc CUDA: $petsc_cuda → $(petsc_cuda ? "native device solve" : "error path only")")

include(joinpath(@__DIR__, "psimple_case.jl"))

backend = CUDABackend()
bind_device!(backend; comm) # node-local rank; equals the global rank on one node
iterations = 300

gmesh = rank == 0 ? cavity_mesh() : nothing
ref = if rank == 0
    sim = run!(bound(incompressible_case(gmesh, cavity_bcs; iterations, pref=0.0)))
    (collect(sim[:U].x.values), collect(sim[:U].y.values), collect(sim[:p].values),
     sim.log.series[:p].initial_residual[1:6], sim.log.series[:Ux].initial_residual[1:6])
else
    nothing
end
Us_x, Us_y, ps, hist_p, hist_ux = MPI.bcast(ref, comm; root=0)

dm = distribute(gmesh; comm=comm)
dm_dev = adapt(backend, dm)
n = dm.partition.n_owned
nloc = n + dm.partition.n_ghost
orig = dm.orig_cells

# NEW SECTION: host-staging vs auto (CUDA-aware when MPI supports it) halo paths

phi_a, phi_b = ScalarField(dm_dev), ScalarField(dm_dev)
vals = zeros(length(dm.cells))
vals[1:n] .= Float64.(orig[1:n])
copyto!(phi_a.values, vals); copyto!(phi_b.values, vals)
H_auto = HaloExchange(dm_dev, 1; comm)
H_staged = HaloExchange(dm_dev, 1; comm, cuda_aware=false)
halo_exchange!(phi_a, H_auto)
halo_exchange!(phi_b, H_staged)

@testset "halo staging vs auto (rank $rank)" begin
    @test Array(phi_a.values) == Array(phi_b.values)
    @test all(Array(phi_a.values)[n+1:nloc] .== Float64.(orig[n+1:nloc]))
end

# NEW SECTION: device solves, those of PETSc or the no-host-fallback error without a CUDA PETSc

case = incompressible_case(dm_dev, cavity_bcs; iterations, pref=0.0)
sim = run!(bound(case))
residuals = map(k -> sim.log.series[k].initial_residual, (p=:p, Ux=:Ux))

dux, duy, dp = field_errors(dm_dev, sim, Us_x, Us_y, ps)
px = Array(sim[:U].x.values)

@testset "psimple GPU cavity (rank $rank)" begin
    @test dux < 1e-5
    @test duy < 1e-5
    @test dp < 1e-5
    @test all(abs(px[i] - Us_x[orig[i]]) < 1e-5 for i ∈ n+1:nloc)
    # early residual history retraces the serial run (residuals are taken before each solve)
    @test residuals.p[1:6] ≈ hist_p rtol = 1e-5
    @test residuals.Ux[1:6] ≈ hist_ux rtol = 1e-5
end
rank == 0 && println("PSIMPLE GPU cavity n=$(MPI.Comm_size(comm)) dux=$dux duy=$duy dp=$dp")

if petsc_cuda
    # BoomerAMG on device fields: runs where hypre executes on the device, errors cleanly otherwise
    ext = Base.get_extension(XCALibre, :XCALibrePETScExt)
    hypre_dev = ext._hypre_on_device(petsclib)
    rank == 0 && println("hypre on device: $hypre_dev")
    case_b = incompressible_case(dm_dev, cavity_bcs; iterations=5, pref=0.0, p_precon=BoomerAMG())
    @testset "BoomerAMG device guard (rank $rank)" begin
        if hypre_dev
            @test run!(bound(case_b)) !== nothing
        else
            err = try (run!(bound(case_b)); nothing) catch e e end
            @test err isa ErrorException
            @test occursin("BoomerAMG(device=true)", err.msg)
        end
    end
else
    @testset "a solve by a non-CUDA PETSc on GPU fields errors (rank $rank)" begin
        err = try (run!(bound(incompressible_case(dm_dev, cavity_bcs; iterations=1, pref=0.0, p_precon=AMG()))); nothing) catch e e end
        @test err isa ErrorException
        @test occursin("not supported on a host-only PETSc", err.msg)
    end
end
