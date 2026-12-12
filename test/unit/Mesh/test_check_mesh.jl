using XCALibre
using Test

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")

@testset "check_mesh" begin
    box = UNV3D_mesh(joinpath(grids_dir, "box32x32x32.unv"), scale=0.001)
    r = check_mesh(box; verbose=false)
    @test (r.dim, r.cells, r.faces, r.nodes) == (3, 32768, 101376, 35937)
    @test all(last.(r.patches) .== 1024)
    @test r.max_nonorthogonality < 1e-6
    @test r.max_skewness < 1e-10
    @test r.max_aspect_ratio ≈ 1 rtol=1e-10
    @test r.min_volume ≈ r.max_volume rtol=1e-10

    quad = UNV2D_mesh(joinpath(grids_dir, "quad40.unv"), scale=0.001)
    r = check_mesh(quad; verbose=false)
    @test r.dim == 2 && r.cells == 1600
    @test r.max_aspect_ratio ≈ 1 rtol=1e-10

    pitz = FOAM3D_mesh(joinpath(grids_dir, "OF_pitzDaily", "polyMesh"), scale=1)
    r = check_mesh(pitz; verbose=false)
    @test 0 < r.mean_nonorthogonality < r.max_nonorthogonality < 90
    @test 0 < r.max_skewness < 1

    io = IOBuffer()
    check_mesh(quad; io)
    out = String(take!(io))
    @test occursin("2D mesh: 1600 cells", out) && occursin("inlet 40", out)

    # millimetre mesh read without `scale`: the units hint
    bfs = UNV2D_mesh(joinpath(grids_dir, "backwardFacingStep_10mm.unv"), scale=1)
    @test_logs (:warn, r"scale") check_mesh(bfs; verbose=false)

    quad.cell_volume[1] = -1.0
    @test_throws ArgumentError check_mesh(quad; verbose=false)
end
