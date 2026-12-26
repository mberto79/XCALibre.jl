# GPU gate (local-only, not CI): the density-based solver on CUDABackend, one GPU per rank (ranks
# share local GPUs via bind_device!), vs the serial CPU run. Laminar, so no linear solve and no
# CUDA-enabled PETSc is needed.
using XCALibre, PETSc, MPI, Test, CUDA

CUDA.functional() || (println("SKIP test_gpu_godunov: CUDA not functional"); exit(0))

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)

include(joinpath(@__DIR__, "godunov_case.jl"))

backend = CUDABackend()
bind_device!(backend; comm)
kw = (iterations=30, pseudo_time=LocalTimeStepping(RK2(); max_courant=0.8, start_courant=0.2, ramp=10))

gmesh = rank == 0 ? cylinder_mesh() : nothing
dm = distribute(gmesh; comm=comm)
sim = compare_godunov("godunov! on GPU ranks", kw, gmesh, dm, comm; tol=1e-8, device=m -> adapt(backend, m))
@test sim[:p].values isa CuArray
