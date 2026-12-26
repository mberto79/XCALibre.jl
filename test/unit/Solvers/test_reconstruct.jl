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
    XCALibre.Solvers.well_balanced_pressure_grad!(g, force, p, rho, ghf, mesh, moments, config; sigma=0.07, kappaf=kappaf, alpha=alpha)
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
