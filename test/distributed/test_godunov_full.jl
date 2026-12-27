# godunov! distributed vs serial (release tier, 2 and 3 ranks): fixed, adaptive and local time steps, laminar and
# KOmegaSST; owned/ghost fields, residual and force histories match to round-off, or with KOmegaSST to the k and
# omega solve tolerance (Krylov.jl serial, PETSc distributed).
using XCALibre, PETSc, MPI, Test

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)

include(joinpath(@__DIR__, "godunov_case.jl"))

cases = [
    ("Rusanov Upwind FEuler fixed dt", (flux=Rusanov(), reconstruction=Upwind(), scheme=FEuler())),
    ("HLLC MUSCL RK2 adaptive dt", (dt=Adaptive(initial=1e-7, max_courant=0.5),)),
    ("HLLC MUSCL RK3 LTS LeastSquares", (gradient=LeastSquares(),
        pseudo_time=LocalTimeStepping(RK3(); max_courant=0.8, start_courant=0.2, ramp=10))),
    ("SST HLLC MUSCL RK2 LTS", (sst=true, iterations=20,
        pseudo_time=LocalTimeStepping(RK2(); max_courant=0.5, start_courant=0.1, ramp=10, turbulence_dt=:mean))),
]
gmesh = rank == 0 ? cylinder_mesh() : nothing
dm = distribute(gmesh; comm=comm)
for (name, kw) ∈ cases
    compare_godunov(name, kw, gmesh, dm, comm)
end

# 3D with KOmegaSST, written in the decomposed OpenFOAM layout at the last iteration
gbox = rank == 0 ? box_mesh() : nothing
ref = if rank == 0
    map(f -> collect(f.values), godunov_fields(run!(bound(box_case(gbox)))))
else
    nothing
end
fields_s = MPI.bcast(ref, comm; root=0)

dbox = distribute(gbox; comm=comm)
tmp = MPI.bcast(rank == 0 ? mktempdir() : nothing, comm; root=0) # one cwd for processor<rank>/
cd(tmp) do
    sim = run!(bound(box_case(dbox; output=Output(format=OpenFOAM(), every=Iterations(10)))))
    nb = dbox.partition.n_owned
    ob = dbox.orig_cells
    err = maximum(relerr(Array(f.values)[1:nb], fs[ob[1:nb]], fs)
        for (f, fs) ∈ zip(godunov_fields(sim), fields_s))
    @testset "3D box KOmegaSST with OpenFOAM output (rank $rank)" begin
        @test err < 1e-9
        # one time directory (named after the pseudo-time), with the fields that have no
        # boundary conditions of their own (rho, y) as well
        proc = joinpath("results", "processor$rank")
        times = filter(!=("constant"), readdir(proc))
        @test length(times) == 1
        for name ∈ ("U", "p", "T", "rho", "k", "omega", "nut", "y")
            @test isfile(joinpath(proc, only(times), name))
        end
    end
    rank == 0 && println("godunov 3D box n=$(MPI.Comm_size(comm)): owned=$err")
end
