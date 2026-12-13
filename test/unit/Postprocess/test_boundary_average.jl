using XCALibre
using StaticArrays
using Test

# The inlet of this mesh is graded towards the wall, so a face-count mean of a linear profile is
# biased low; the area-weighted mean of face values φ_f = y_f is exact: (y_min + y_max)/2.

@testset "boundary_average is area weighted" begin
    mesh = UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"),
                               "flatplate_2D_lowRe.unv"), scale=0.001)
    model = Physics(
        time = Steady(), fluid = Fluid{Incompressible}(nu=1e-5), turbulence = RANS{Laminar}(),
        energy = Energy{Isothermal}(), domain = mesh)
    BCs = assign(region=mesh, (
        U = [DirichletFunction(:inlet, (x, t, i) -> SVector(x[2], 2x[2], 0.0)), Zerogradient(:outlet),
             Zerogradient(:wall), Zerogradient(:top)],
        p = [DirichletFunction(:inlet, (x, t, i) -> x[2]), Zerogradient(:outlet),
             Zerogradient(:wall), Zerogradient(:top)],
    ))
    setup = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-8, relax=1.0)
    config = Configuration(
        solvers=(U=setup, p=setup), schemes=(U=Schemes(), p=Schemes()),
        runtime=Runtime(iterations=1, write_interval=-1, time_step=1),
        hardware=Hardware(backend=CPU(), workgroup=1024), boundaries=BCs)

    inlet = mesh.boundaries[findfirst(b -> b.name == :inlet, mesh.boundaries)].IDs_range
    y = [mesh.faces[f].centre[2] for f ∈ inlet]
    areas = [mesh.faces[f].area for f ∈ inlet]
    ymid = (minimum(y .- areas/2) + maximum(y .+ areas/2))/2
    @test maximum(areas)/minimum(areas) > 2 # graded patch
    @test abs(sum(y)/length(y) - ymid) > 0.1*ymid # a face-count mean would fail below

    initialise!(model.momentum.p, 0.0)
    initialise!(model.momentum.U, [0.0, 0.0, 0.0])
    @test boundary_average(:inlet, model.momentum.p, BCs.p, config) ≈ ymid rtol=1e-12
    Ubar = boundary_average(:inlet, model.momentum.U, BCs.U, config)
    @test Ubar isa SVector{3}
    @test Ubar ≈ [ymid, 2ymid, 0.0] rtol=1e-12
end
