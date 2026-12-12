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

    qmesh = UNV2D_mesh(joinpath(grids_dir, "quad40.unv"), scale=0.001)
    r = check_mesh(qmesh; verbose=false)
    @test r.dim == 2 && r.cells == 1600
    @test r.max_aspect_ratio ≈ 1 rtol=1e-10

    pitz = FOAM3D_mesh(joinpath(grids_dir, "OF_pitzDaily", "polyMesh"), scale=1)
    r = check_mesh(pitz; verbose=false)
    @test 0 < r.mean_nonorthogonality < r.max_nonorthogonality < 90
    @test 0 < r.max_skewness < 1

    # 2 x 2 cells of 38 x 1: aspect ratio 38
    pts = [Point(0.0, 0.0, 0.0), Point(76.0, 0.0, 0.0), Point(0.0, 2.0, 0.0), Point(76.0, 2.0, 0.0)]
    edges = [line!(pts, 1, 2, 2), line!(pts, 3, 4, 2), line!(pts, 1, 3, 2), line!(pts, 2, 4, 2)]
    patches = [Patch(:inlet, [3]), Patch(:outlet, [4]), Patch(:bottom, [1]), Patch(:top, [2])]
    block = generate!(MeshBuilder2D(pts, edges, patches, [quad(edges, [1, 2, 3, 4])]))
    stretched = XCALibre.UNV2.update_mesh_format(block, Int64, Float64)
    @test check_mesh(stretched; verbose=false).max_aspect_ratio ≈ 38 rtol=1e-10

    io = IOBuffer()
    check_mesh(qmesh; io)
    out = String(take!(io))
    @test occursin("2D mesh: 1600 cells", out) && occursin("inlet 40", out)

    # millimetre mesh read without `scale`: the units hint
    bfs = UNV2D_mesh(joinpath(grids_dir, "backwardFacingStep_10mm.unv"), scale=1)
    @test_logs (:warn, r"scale") check_mesh(bfs; verbose=false)

    qmesh.cell_volume[1] = -1.0
    @test_throws ArgumentError check_mesh(qmesh; verbose=false)
end
