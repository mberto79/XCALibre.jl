# volume_integral, weighted_volume_integral, volume_average and total_volume on a distributed mesh:
# each rank sums its owned cells and every rank returns the serial value for the whole domain.
using XCALibre, PETSc, MPI, Test

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)

function integrals(mesh)
    config = (hardware=Hardware(backend=CPU(), workgroup=1024),)
    xc = [c.centre for c ∈ mesh.cells]
    p = ScalarField(mesh)
    U = VectorField(mesh)
    p.values .= [1.0 + 3.0x[1] - 2.0x[2] for x ∈ xc]
    U.x.values .= [0.5 + 40.0x[2] for x ∈ xc]
    U.y.values .= [-20.0x[1] for x ∈ xc]
    w(x, y, z) = 1.0 + x
    (total_volume(mesh, config), volume_integral(p, config), volume_integral(U, config),
     weighted_volume_integral(p, w, config), weighted_volume_integral(U, w, config),
     volume_average(p, config), volume_average(U, config))
end

gmesh = rank == 0 ? FOAM3D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "OF_pitzDaily", "polyMesh")) : nothing
ref = MPI.bcast(rank == 0 ? integrals(gmesh) : nothing, comm; root=0)
dist = integrals(distribute(gmesh; comm=comm))

@testset "distributed volume integrals (rank $rank)" begin
    for (s, d) ∈ zip(ref, dist)
        @test d ≈ s rtol=1e-12
    end
end
