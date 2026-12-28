using XCALibre
using KernelAbstractions
using LinearAlgebra
using StaticArrays
using Test

@testset "face-flux reconstruction includes boundary faces" begin
    config = (hardware=Hardware(backend=CPU(), workgroup=1024),)
    expected = SVector(2.0, -1.0, 0.5)

    cases = (
        # hex cavity: well conditioned, exercises the determinant tolerance scaling
        (joinpath(pkgdir(XCALibre), "test", "grids", "OF_cavity_hex", "polyMesh"), 0.001),
        # pitzDaily is one cell thick with an empty patch, so m33 is zero without boundary faces
        (joinpath(pkgdir(XCALibre), "examples", "0_GRIDS", "OF_pitzDaily", "polyMesh"), 1.0),
    )

    for (mesh_file, scale) ∈ cases
        mesh = FOAM3D_mesh(mesh_file, scale=scale)

        Uf = FaceVectorField(mesh)
        initialise!(Uf, expected)
        phif = FaceScalarField(mesh)
        flux!(phif, Uf, config)

        U = VectorField(mesh)
        moments = KernelAbstractions.allocate(CPU(), Float64, length(mesh.cells), 9)
        XCALibre.Solvers.reconstruct!(U, phif, moments, config)
        @test maximum(norm(U[cID] - expected) for cID in eachindex(U)) < 1e-12
    end
end

@testset "interface forces and face values" begin
    config = (hardware=Hardware(backend=CPU(), workgroup=1024),)
    mesh = FOAM3D_mesh(joinpath(pkgdir(XCALibre), "test", "grids", "OF_cavity_hex", "polyMesh"), scale=0.001)
    x(c) = c.centre[1]
    alpha, rho, p, g = ScalarField(mesh), ScalarField(mesh), ScalarField(mesh), VectorField(mesh)
    kappaf, ghf, rDf, phi, force = ntuple(_ -> FaceScalarField(mesh), 5)
    alpha.values .= x.(mesh.cells) ./ maximum(x.(mesh.cells)); initialise!(rho, 1.0)
    initialise!(kappaf, 3.0); initialise!(rDf, 1.0)

    # surface tension: the momentum equation takes -∇p_rgh with the force of the face flux in it
    moments = KernelAbstractions.allocate(CPU(), Float64, length(mesh.cells), 9)
    XCALibre.Solvers.well_balanced_pressure_grad!(g, force, p, FaceScalarField(mesh), rho, ghf, mesh, moments, config; sigma=0.07, kappaf=kappaf, alpha=alpha)
    XCALibre.Solvers.surface_tension_flux!(rDf, 0.07, kappaf, alpha, phi, config)
    @test force.values ≈ -phi.values && maximum(abs, phi.values) > 0

    # van Leer takes the face midpoint of a linear profile on a uniform mesh, for either flow direction
    ∇alpha = Grad{Gauss}(alpha)
    fill!(∇alpha.result.x.values, 1/maximum(x.(mesh.cells)))
    alphaf, linear = FaceScalarField(mesh), FaceScalarField(mesh)
    interpolate!(linear, alpha, config)
    for direction ∈ (1.0, -1.0)
        initialise!(phi, direction)
        interpolate_vanleer!(alphaf, alpha, ∇alpha, phi, config)
        @test alphaf.values ≈ linear.values rtol=1e-8
    end
end

@testset "a linear p_rgh gives its gradient in every cell: beside walls of given value, top $(nameof(typeof(top)))" for (G, top) in (
        (SVector(3.0, 2.0, 1.0), Neumann(:top, 1.0)), (SVector(3.0, 2.0, 0.0), Empty(:top)))
    mesh = FOAM3D_mesh(joinpath(pkgdir(XCALibre), "test", "grids", "OF_cavity_hex", "polyMesh"), scale=0.001)
    BCs = assign(region=mesh, (p_rgh=[DirichletFunction(:walls, (x, t, i) -> G⋅x), top],)).p_rgh
    config = (hardware=Hardware(backend=CPU(), workgroup=1024),)
    p, uniform, g = ScalarField(mesh), ScalarField(mesh), VectorField(mesh)
    pf, zerof, rDf, force = ntuple(_ -> FaceScalarField(mesh), 4)
    p.values .= [G⋅c.centre for c in mesh.cells]
    initialise!(uniform, 1.0); initialise!(rDf, 0.5)
    moments = KernelAbstractions.allocate(CPU(), Float64, length(mesh.cells), 9)

    XCALibre.Solvers.pressure_face_values!(pf, p, BCs, 0.0, config)
    XCALibre.Solvers.well_balanced_pressure_grad!(g, force, p, pf, uniform, zerof, mesh, moments, config; kappaf=zerof, alpha=uniform)
    @test maximum(norm(g[i] - G) for i in eachindex(g)) < 1e-10
    XCALibre.Solvers.pressure_grad!(p, pf, force, zerof, rDf, config) # -∇p_rgh
    XCALibre.Solvers.reconstruct!(g, force, moments, config)
    @test maximum(norm(g[i] + G) for i in eachindex(g)) < 1e-10
end
