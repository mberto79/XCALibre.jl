# compute_geometry! on meshes from every reader, update_geometry! and rebind! on the same mesh
using XCALibre.Driver: Region
using StaticArrays: SVector

const MC_GEOMETRY = (:cell_centre, :cell_volume, :cell_nsign, :face_centre, :face_normal, :face_e,
    :face_area, :face_delta, :face_weight, :face_gDiff, :face_nodes)
mc_snap(m) = map(s -> copy(getfield(m, s)), MC_GEOMETRY)
mc_quiet(f) = redirect_stdout(f, devnull)
mc_grid(f...) = joinpath(pkgdir(XCALibre), f...)

function mc_blocks()
    P, line = XCALibre.Point, XCALibre.line!
    pts = [P(0.0,0.0,0.0), P(1.0,0.0,0.0), P(0.0,1.0,0.0), P(1.3,1.1,0.0)]
    edges = [line(pts,1,2,4), line(pts,3,4,4), line(pts,1,3,4), line(pts,2,4,4)]
    patches = [XCALibre.Patch(:left,[3]), XCALibre.Patch(:right,[4]), XCALibre.Patch(:bottom,[1]),
        XCALibre.Patch(:top,[2])]
    mc_quiet(() -> XCALibre.UNV2.update_mesh_format(XCALibre.generate!(XCALibre.MeshBuilder2D(pts, edges,
        patches, [XCALibre.quad(edges,[1,2,3,4])])), Int64, Float64))
end

const MC_READERS = (
    ("UNV2 triangles", s -> UNV2D_mesh(mc_grid("examples/0_GRIDS/trig.unv"); scale=s)),
    ("UNV2 quads", s -> UNV2D_mesh(mc_grid("examples/0_GRIDS/quad.unv"); scale=s)),
    ("BlockMesher", s -> s == 1 ? mc_blocks() : nothing),
    ("UNV3", s -> UNV3D_mesh(mc_grid("test/grids/OF_cavity_hex/cavity_hex.unv"); scale=s)),
    ("UNV3 tetrahedra, faces oriented at read", s -> UNV3D_mesh(mc_grid("examples/0_GRIDS/bfs_unv_tet_15mm.unv"); scale=s)),
    ("OpenFOAM", s -> FOAM3D_mesh(mc_grid("test/grids/OF_graded_channel/polyMesh"); scale=s)))

@testset "compute_geometry! $name" for (name, read) ∈ MC_READERS
    m = mc_quiet(() -> read(1.0))
    as_read = mc_snap(m)
    compute_geometry!(m)
    @test isequal(mc_snap(m), as_read)
    points = copy(m.node_coords)
    # moved points: the mesh read at another scale
    scaled = mc_quiet(() -> read(1.25))
    if scaled !== nothing
        m.node_coords .*= 1.25
        compute_geometry!(m)
        @test isequal(mc_snap(m), mc_snap(scaled))
    end
    # an uneven move, then back
    dz = m isa Mesh2 ? 0.0 : 1.0
    m.node_coords .= [p + 1e-3*SVector(sin(i), cos(i), dz*sin(2i)) for (i, p) ∈ enumerate(points)]
    compute_geometry!(m)
    @test m.cell_volume != as_read[2]
    m.node_coords .= points
    compute_geometry!(m)
    @test isequal(mc_snap(m), as_read)
end

mc_region(m) = Region(:main, m, Clock(), (;), nothing)
struct MCMesh <: XCALibre.Mesh.AbstractMesh end

@testset "update_geometry! on any serial mesh" begin
    path = mc_grid("examples/0_GRIDS/trig.unv")
    for m ∈ (mc_quiet(() -> UNV2D_mesh(path; float_type=Float32)), reorder_mesh!(mc_quiet(() -> UNV2D_mesh(path))))
        volumes = copy(m.cell_volume)
        @test update_geometry!(mc_region(m)) isa Region
        @test m.cell_volume ≈ volumes rtol=1e-5
    end
    @test_throws MeshChangeError update_geometry!(mc_region(MCMesh()))
end

mc_fields(sim) = map(XCALibre.Testing._arrays, sim.region.fields)

@testset "a run after update_geometry! or rebind! on the same mesh" begin
    cd(mktempdir()) do
        case() = XCALibre.Testing.conduction_case()
        plain = run!(Simulation(case()...))
        updated = Simulation(case()...)
        update_geometry!(updated)
        run!(updated)
        @test isequal(mc_fields(updated), mc_fields(plain))
        rebound = Simulation(case()...)
        mesh = rebound.region.domain
        rebind!(rebound, mesh)
        @test rebound.region.domain === mesh
        run!(rebound)
        @test isequal(mc_fields(rebound), mc_fields(plain))
        @test_throws ArgumentError rebind!(start_run!(Simulation(case()...)), mesh)
        @test_throws MeshChangeError rebind!(Simulation(case()...), mesh)
        sim = Simulation(case()...)
        @test_throws MeshChangeError rebind!(sim, sim.region.domain, identity)
        cavity(n=3) = XCALibre.Testing.cavity_case(iterations=n)
        stepped() = (sim = Simulation(cavity()...); start_run!(sim); step!(sim); finish!(sim))
        # between runs, the next run starts afresh: as a new simulation from the fields after one step
        fresh = let (model, config) = cavity(2), ref = stepped()
            foreach((a, b) -> copyto!(a.values, b.values), (model.momentum.U.x, model.momentum.U.y,
                model.momentum.U.z, model.momentum.p), (ref[:U].x, ref[:U].y, ref[:U].z, ref[:p]))
            mc_fields(run!(Simulation(model, config)))[(:U, :p)]
        end
        @testset "$name between runs" for (name, change!) ∈ (("rebind!", s -> rebind!(s, s.region.domain)),
                ("update_geometry!", update_geometry!))
            sim = change!(stepped())
            @test sim.status === :ready
            @test isequal(mc_fields(run!(sim))[(:U, :p)], fresh)
        end
    end
end
