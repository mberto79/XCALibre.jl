# Meshes: wall distance, bounding box and LES Empty distance, check_mesh, reordering, readers and writer,
# face orientation, boundary distance, UNV2D geometry. MeshWave runs on every backend; the distributed bounding box,
# check_mesh and reordered solve are mpi rows; the rest is host code.
include(joinpath(@__DIR__, "common.jl"))
using XCALibre.Distribute: check_ghosts
using XCALibre.Mesh: _get_int, total_boundary_faces
using SparseMatricesCSR: sparsecsr
import XCALibre.Mesh: boundary_distance, weight_delta_e, _outward_edge_signs, _outward_face_signs

const GRIDS = pkgdir(XCALibre, "examples", "0_GRIDS")
const TEST_GRIDS = pkgdir(XCALibre, "test", "grids")

const TET = test_mesh_3d(6, 4, 4; jitter=0.15, cells=:tet)
const RQ = test_mesh_2d(30, 6; jitter=0.2) # row-major along the long side: RCM and Morton both shorten it

# NEW SECTION: wall distance
wall_config(tb) = Configuration(schemes=(y=Schemes(),), solvers=(y=SolverSetup(solver=Cg(), preconditioner=Jacobi(), rtol=1e-6, itmax=2000),), boundaries=(;))

function wall_y(tb, mesh, walls; method=MeshWave(), periodic_patches=())
    m = backend_mesh(tb, mesh; periodic_patches)
    y = ScalarField(m)
    wall_distance!(method, y, m, walls, wall_config(tb))
    is_distributed(tb) && @test check_ghosts(m, y) == 0
    host_cells(tb, m, y)
end

# brute force over the wall faces
function exact_wall_distance(mesh, walls)
    fIDs = reduce(vcat, [collect(b.IDs_range) for b ∈ mesh.boundaries if b.name ∈ walls])
    [minimum(norm(c - XCALibre.Calculate.closest_point_face(c, mesh.face_centre[f],
        view(mesh.face_nodes, mesh.face_nodes_range[f]), mesh.node_coords)) for f ∈ fIDs) for c ∈ mesh.cell_centre]
end

const MW_RTOL = TB.name === :mpi ? 0.0 : 1e-12 # distributed MeshWave reads the same faces: bitwise

@testset "wall distance" begin
    @testset "MeshWave on tetrahedra: never below exact, close to it" begin
        y = on_backend(tb -> wall_y(tb, TET, (:bottom, :left)); rtol=MW_RTOL)
        yexact = exact_wall_distance(TET, (:bottom, :left))
        @test all(y .>= yexact .* (1 - 1e-12)) && sum(y ./ yexact .- 1)/length(y) < 0.01
    end

    # a slanted wall continues across the periodic pair: y is the distance to its line, but near the ends without the pair
    @testset "MeshWave across a periodic pair" begin
        a = 0.5
        mesh = test_mesh_2d(8, 8; skew=a)
        line = [(x[1] - a*x[2])/sqrt(1 + a^2) for x ∈ mesh.cell_centre]
        off(y) = maximum(abs, y .- line)/maximum(line)
        alone, paired = wall_y(SERIAL, mesh, (:left,)), on_backend(tb -> wall_y(tb, mesh, (:left,); periodic_patches=[(:bottom, :top)]); rtol=MW_RTOL)
        @test off(paired) < 0.02 < 0.1 < off(alone) # 1.1%: a cell at the seam starts from the wall faces of its own side
    end

    if TB.name === :cpu
        @testset "MeshWave exact around a convex corner, Float32 mesh" begin
            step(TF) = UNV2D_mesh(joinpath(GRIDS, "backwardFacingStep_10mm.unv"), scale=TF(0.001), float_type=TF)
            yexact = exact_wall_distance(step(Float64), (:wall,))
            @test wall_y(SERIAL, step(Float64), (:wall,)) ≈ yexact rtol=1e-12
            y32 = wall_y(SERIAL, step(Float32), (:wall,))
            @test eltype(y32) == Float32 && isapprox(y32, yexact; rtol=1e-5)
        end

        @testset "Poisson, clamp, method selection, unknown walls" begin
            square = test_mesh_2d(3, 3)
            @test maximum(wall_y(SERIAL, square, (:bottom, :top); method=Poisson())) ≈ 0.5270 atol=1e-3 # exact 0.5; stopping early gave less
            phi, y = ScalarField(square), ScalarField(square)
            initialise!(phi, -1.0); initialise!(y, 1.0)
            XCALibre.Calculate.normal_distance!(y, phi, Grad(phi; mesh=square, bcs=Prefilled()))
            @test all(iszero, y.values) # a negative estimate clamps to zero
            @test KOmegaSST().wall_distance isa MeshWave && KOmegaLKE(Tu=0.01, wall_distance=Poisson()).wall_distance isa Poisson
            @test Poisson().iterations == 1000 && Poisson(iterations=50).iterations == 50
            @test_throws ErrorException XCALibre.Calculate.wall_distance_BCs(square, (:missing_wall,), wall_config(SERIAL))
        end
    end
end

# NEW SECTION: bounding box, LES Empty distance and check_mesh (global on a distributed mesh)
function moved_slab()
    s = test_mesh_3d(6, 5, 1; skew=0.3)
    s.node_coords .+= Ref(SVector(1.0, 2.0, 3.0)) # origin outside: a box started from zero would show
    compute_geometry!(s)
end
slab_bcs(m) = bind_patches((U=[Wall(:left, [0.0, 0.0, 0.0]), Zerogradient(:right), Wall(:bottom, [0.0, 0.0, 0.0]),
    Zerogradient(:top), Empty(:back), Empty(:front)],), m).U
coord_extrema(mesh) = (SVector{3}(ntuple(d -> minimum(c[d] for c ∈ mesh.node_coords), 3)),
    SVector{3}(ntuple(d -> maximum(c[d] for c ∈ mesh.node_coords), 3)))

function box_delta(tb, slab)
    m = backend_mesh(tb, slab)
    pmin, pmax = bounding_box(m)
    distance, power = XCALibre.Calculate.length_scaling(m, slab_bcs(m))
    [pmin, pmax, SVector(distance, power, 0.0)]
end

figures(r) = Float64[r.dim, r.cells, r.faces, last.(r.patches)..., r.bounding_box[1]..., r.bounding_box[2]..., r.min_volume,
    r.max_volume, r.max_nonorthogonality, r.mean_nonorthogonality, r.max_skewness, r.max_aspect_ratio]

@testset "bounding box and check_mesh" begin
    if TB.name === :mpi
        @testset "distributed bounding box, LES Empty distance and check_mesh equal serial" begin
            slab = moved_slab()
            @test maxdiff(box_delta(TB, slab), box_delta(SERIAL, slab)) <= 1e-12*scale(box_delta(SERIAL, slab))
            r = check_mesh(backend_mesh(TB, TET); verbose=false)
            @test ismissing(r.nodes) # nodes have no global ids
            @test maxdiff(figures(r), figures(check_mesh(TET; verbose=false))) <= 1e-10*scale(figures(r))
        end
    end

    if TB.name === :cpu
        @testset "bounding box, LES Empty distance, partition without boundary faces, Float32 box" begin
            m = moved_slab()
            pmin, pmax, (distance, power) = box_delta(SERIAL, m)
            @test (pmin, pmax) == coord_extrema(m) && all(pmin .> 0)
            @test distance ≈ 1.0 rtol=1e-12 # slab thickness
            @test power == 0.5
            interior = Mesh3(m.cells, m.cell_nodes, m.cell_faces, m.cell_neighbours, m.cell_nsign,
                m.faces, m.face_nodes, similar(m.boundaries, 0), m.nodes, m.node_cells, m.boundary_cellsID)
            @test total_boundary_faces(interior) == 0 && bounding_box(interior) == coord_extrema(m)
            @test XCALibre.Calculate.length_scaling(interior, ()) == (1.0, 1/3)
            @test eltype(bounding_box(test_mesh_3d(2, 2, 2; float_type=Float32))[1]) == Float32
        end

        @testset "check_mesh counts, quality, report and errors" begin
            r = check_mesh(test_mesh_3d(4, 4, 4); verbose=false)
            @test (r.dim, r.cells, r.faces, r.nodes) == (3, 64, 240, 125) && all(last.(r.patches) .== 16)
            @test r.max_nonorthogonality < 1e-6 && r.max_skewness < 1e-10
            @test r.max_aspect_ratio ≈ 1 rtol=1e-10
            @test r.min_volume ≈ r.max_volume rtol=1e-10
            r = check_mesh(TET; verbose=false)
            @test 0 < r.mean_nonorthogonality < r.max_nonorthogonality < 90 && 0 < r.max_skewness < 1
            @test check_mesh(test_mesh_2d(2, 2; lengths=(76.0, 2.0)); verbose=false).max_aspect_ratio ≈ 38 rtol=1e-10
            q = test_mesh_2d(8, 8)
            io = IOBuffer()
            @test check_mesh(q; io).dim == 2
            out = String(take!(io))
            @test occursin("2D mesh: 64 cells", out) && occursin("left 8", out)
            # millimetre mesh read without `scale`: the units hint
            @test_logs (:warn, r"scale") check_mesh(test_mesh_2d(4, 4; lengths=(1000.0, 1000.0)); verbose=false)
            q.cell_volume[1] = -1.0
            @test_throws ArgumentError check_mesh(q; verbose=false)
        end

        @testset "DILU diagonal extraction on an empty matrix" begin
            D = Float64[]
            XCALibre.Solve.extract_diagonal!(D, Int[], sparsecsr(Int[], Int[], Float64[], 0, 0))
            @test isempty(D)
        end
    end
end

# NEW SECTION: reordering
function conduction(tb, mesh)
    m = backend_mesh(tb, mesh)
    model = Physics(material=ConductingSolid(rho=1.0, cp=1.0, kappa=1.0), energy=Conduction(), domain=m)
    config = Configuration(solvers=(T=SolverSetup(solver=Cg(), preconditioner=Jacobi(),
        rtol=1e-13, atol=1e-14, itmax=20000),), schemes=(T=Schemes(),), initial=(T=0.0,),
        boundaries=(T=[Dirichlet(:left, 50.0), Zerogradient(:right), Dirichlet(:bottom, 10.0), Zerogradient(:top)],))
    host_cells(tb, m, run!(Simulation(model, config; time=Steady(iterations=1, stop_when=Converged(1e-12)), output=nothing))[:T])
end

function consistent_connectivity(m)
    owners = m.face_ownerCells
    all(begin
        o = owners[m.cell_faces[j]]
        m.cell_neighbours[j] == (o[1] == i ? o[2] : o[1]) && m.cell_nsign[j] == (o[1] == i ? 1 : -1)
    end for i ∈ eachindex(m.cell_volume) for j ∈ m.cell_faces_range[i]) &&
    all(i ∈ view(m.node_cells, m.node_cells_range[n]) for i ∈ eachindex(m.cell_volume) for n ∈ view(m.cell_nodes, m.cell_nodes_range[i])) &&
    all(m.boundary_cellsID[f] == owners[f][1] for f ∈ eachindex(m.boundary_cellsID))
end
neighbour_distance(m) = sum(f -> abs(Int(f[1]) - Int(f[2])), m.face_ownerCells[length(m.boundary_cellsID)+1:end])

@testset "reordering" begin
    if TB.name === :mpi
        @testset "a reordered mesh distributed solves like serial" begin
            reordered = reorder_mesh!(deepcopy(RQ))
            T = conduction(SERIAL, reordered)
            @test maxdiff(conduction(TB, reordered), T) <= 1e-8*scale(T)
        end
    end

    if TB.name === :cpu
        @testset "reorder_mesh! keeps the solution and the connectivity" begin
            T = conduction(SERIAL, RQ)
            for method ∈ (:rcm, :morton)
                reordered = deepcopy(RQ)
                perm = XCALibre.Mesh._reorder_mesh!(reordered, method)
                @test perm !== nothing && consistent_connectivity(reordered)
                @test conduction(SERIAL, reordered) ≈ T[perm] rtol=1e-10
            end
        end

        @testset "connections: either order of a pair, one pair per patch, kept by reorder_mesh!" begin
            joined(m) = Set(zip(m.connections.face, m.connections.partner))
            m = connect(deepcopy(RQ), [(:bottom, :top)])
            @test Set(reverse.(joined(connect(RQ, [(:top, :bottom)])))) == joined(m)
            @test_throws ArgumentError connect(RQ, [(:bottom, :top), (:top, :bottom)])
            @test length(bind_patches((φ=[Periodic(:top, :bottom), Zerogradient(:left), Zerogradient(:right)],), m).φ) == 4
            pair = joined(connect(reorder_mesh!(deepcopy(RQ)), [(:bottom, :top)]))
            reorder_mesh!(m)
            @test joined(m) == pair && all(((k, f),) -> m.connections.pair[f] == k, enumerate(m.connections.face))
        end

        @testset "connections: a turn with a shift along its axis; the shift follows the nodes; errors" begin
            # a quarter of a tube that rises by 0.3 along the axis x through (0, 2, 1)
            origin, square = SVector(0.0, 2.0, 1.0), test_mesh_3d(3, 3, 3)
            square.node_coords .= [origin + SVector(x[3] + 0.3x[2], (1 + x[1])*cospi(x[2]/2), (1 + x[1])*sinpi(x[2]/2)) for x ∈ square.node_coords]
            compute_geometry!(square)
            tube = connect(square, [Periodic(:bottom, :top; axis=(2, 0, 0), origin)])
            (; rotation, distance) = first(tube.connections.transform)
            @test rotation ≈ [1 0 0; 0 0 -1; 0 1 0] && rotation*origin + distance ≈ origin + SVector(0.3, 0, 0)
            @test XCALibre.Mesh.keeps(tube, SVector(-9.81, 0, 0)) && !XCALibre.Mesh.keeps(tube, SVector(-9.81, 0.1, 0))
            @test_throws "not along the axis" XCALibre.Solvers.checked_gravity(tube, SVector(0.0, -9.81, 0.0))
            shifted = connect(deepcopy(RQ), [(:bottom, :top)])
            shifted.node_coords .*= 3
            compute_geometry!(shifted)
            @test first(shifted.connections.transform).distance ≈ 3first(connect(RQ, [(:bottom, :top)]).connections.transform).distance
            @test_throws "No match" connect(test_mesh_2d(4, 4), [Periodic(:bottom, :left; axis=(0, 0, 1), origin=(0.1, 0, 0))])
            @test_throws "lies on the axis" connect(test_mesh_2d(4, 4), [Periodic(:bottom, :top; axis=(0, 0, 1), origin=(0.5, 0, 0))])
            @test_throws "non-zero" Periodic(:bottom, :left; axis=(0, 0, 0))
        end

        tet = test_mesh_3d(12, 3, 3; jitter=0.15, cells=:tet)
        @testset "reorder_mesh! on a 3D mesh" begin
            reordered = deepcopy(tet)
            perm = XCALibre.Mesh._reorder_mesh!(reordered, :rcm)
            @test reordered.cell_volume == tet.cell_volume[perm] && sort(reordered.node_coords) == sort(tet.node_coords)
            @test [b.IDs_range for b ∈ reordered.boundaries] == [b.IDs_range for b ∈ tet.boundaries]
            @test consistent_connectivity(reordered) && neighbour_distance(reordered) < neighbour_distance(tet)/2
            @test XCALibre.Mesh._reorder_mesh!(reordered, :rcm) === nothing # an ordered mesh is left as it is
        end

        @testset "the stored mesh follows a reordered mesh" begin
            IOFormats = XCALibre.IOFormats
            mktempdir() do dir
                cd(dir) do
                    IOFormats.initialise_writer(OpenFOAM(), tet)
                    @test IOFormats._foam_mesh_matches("constant/polyMesh", IOFormats.FoamLayout(tet))
                    # reorder_mesh! leaves the files alone; the writer replaces them before writing
                    reordered = reorder_mesh!(deepcopy(tet))
                    @test !IOFormats._foam_mesh_matches("constant/polyMesh", IOFormats.FoamLayout(reordered))
                    IOFormats.initialise_writer(OpenFOAM(), reordered)
                    back = FOAM3D_mesh("constant/polyMesh")
                    @test back.cell_volume ≈ reordered.cell_volume && consistent_connectivity(back)
                    @test IOFormats._foam_mesh_matches("constant/polyMesh", IOFormats.FoamLayout(reordered))
                    # partitioning rewrites them too, since decomposed output indexes the partitioned mesh
                    again = reorder_mesh!(deepcopy(tet); method=:morton)
                    @test !IOFormats._foam_mesh_matches("constant/polyMesh", IOFormats.FoamLayout(again))
                    partition_mesh(again, 2; dir="parts")
                    @test FOAM3D_mesh("constant/polyMesh").cell_volume ≈ again.cell_volume
                end
            end
        end
    end
end

# NEW SECTION: readers and OpenFOAM writer (host)
mesh_types_are(mesh, TI, TF) = _get_int(mesh) === TI && value_type(mesh) === TF &&
    !hasfield(typeof(mesh), :get_float) && !hasfield(typeof(mesh), :get_int) && eltype(mesh.cell_nsign) === Int8 &&
    all(a -> eltype(a) === TI, (mesh.cell_nodes, mesh.cell_faces, mesh.cell_neighbours, mesh.face_nodes, mesh.node_cells,
        mesh.boundary_cellsID, mesh.cells[1].nodes_range, mesh.cells[1].faces_range, mesh.faces[1].nodes_range,
        mesh.faces[1].ownerCells, mesh.boundaries[1].IDs_range, mesh.nodes[1].cells_range)) &&
    all(a -> eltype(a) === TF, (mesh.cells[1].centre, mesh.faces[1].centre, mesh.faces[1].normal, mesh.nodes[1].coords)) &&
    typeof(mesh.cells[1].volume) === TF && typeof(mesh.faces[1].area) === TF

if TB.name === :cpu
    @testset "readers and writer" begin
        foam_cavity = joinpath(TEST_GRIDS, "OF_cavity_hex", "polyMesh")
        unv_cavity = joinpath(TEST_GRIDS, "OF_cavity_hex", "cavity_hex.unv")
        unv3 = UNV3D_mesh(unv_cavity, scale=0.001)
        foam3 = FOAM3D_mesh(foam_cavity, scale=1.0)
        @testset "summaries, UNV3D equals FOAM3D, default types" begin
            quad = UNV2D_mesh(joinpath(TEST_GRIDS, "quad40.unv"), scale=0.001)
            @test sprint(println, quad) == "2D Mesh with:\n-> 1600 cells\n-> 3280 faces\n-> 1681 nodes\n"
            @test sprint(println, unv3) == sprint(println, foam3) == "3D Mesh with:\n-> 125 cells\n-> 450 faces\n-> 216 nodes\n"
            @test getproperty.(unv3.cells, :centre) ≈ getproperty.(foam3.cells, :centre)
            @test getproperty.(unv3.cells, :volume) ≈ getproperty.(foam3.cells, :volume)
            @test all(m -> mesh_types_are(m, Int32, Float64), (quad, unv3, foam3))
        end

        @testset "boundary assignment requires each patch exactly once" begin
            @test patch_index.(bind_patches((T=[Dirichlet(:walls, 0.0), Dirichlet(:top, 1.0)],), foam3).T) == (1, 2)
            err = try bind_patches((T=[Dirichlet(:walls, 0.0), Dirichlet(:walls, 1.0)],), foam3); nothing catch e; e end
            @test err isa ArgumentError
            @test contains(sprint(showerror, err), "missing top") && contains(sprint(showerror, err), "assigned more than once walls")
        end

        @testset "OpenFOAM boundary groups are ignored" begin
            boundaries = XCALibre.FoamMesh.read_boundary(joinpath(foam_cavity, "boundary"), Int32, Float64)
            @test getproperty.(boundaries, :name) == [:walls, :top]
            @test getproperty.(boundaries, :nFaces) == Int32[125, 25]
            @test getproperty.(boundaries, :startFace) == Int32[301, 426]
            mktempdir() do dir
                malformed = joinpath(dir, "boundary")
                write(malformed, "FoamFile { version 2.0; class polyBoundaryMesh; object boundary; }\n2\n(\n    onlyPatch\n    {\n        type patch;\n        nFaces 1;\n        startFace 0;\n    }\n)\n")
                @test_throws ArgumentError XCALibre.FoamMesh.read_boundary(malformed, Int32, Float64)
            end
        end

        @testset "OpenFOAM polyhedral geometry" begin
            warped = [XCALibre.Mesh.Node(SVector(p...), 0:0) for p ∈ ((0.0, 0.0, 0.0), (2.0, 0.0, 0.2), (2.0, 1.0, 0.0), (0.0, 1.0, -0.1))]
            g = XCALibre.Mesh.face_geometry(warped, 1:4, SVector(1.0, 0.5, 0.025))
            @test g[1] ≈ SVector(-0.07396705090823069, 0.14793410181646136, 0.9862273454430758)
            @test g[2] ≈ 2.027929979067325
            @test g[3] ≈ SVector(1.0024316109422493, 0.49969604863221884, 0.025227963525835864)
            mktempdir() do dir
                write(joinpath(dir, "points"), "12\n(\n(-1 -1 0)\n(1 -1 0)\n(1 1 0)\n(-1 1 0)\n(-0.5 -0.5 1)\n(0.5 -0.5 1)\n(0.5 0.5 1)\n(-0.5 0.5 1)\n(-0.5 -0.5 2)\n(0.5 -0.5 2)\n(0.5 0.5 2)\n(-0.5 0.5 2)\n)\n")
                write(joinpath(dir, "faces"), "11\n(\n4(4 5 6 7)\n4(0 3 2 1)\n4(0 1 5 4)\n4(1 2 6 5)\n4(2 3 7 6)\n4(3 0 4 7)\n4(8 9 10 11)\n4(4 5 9 8)\n4(5 6 10 9)\n4(6 7 11 10)\n4(7 4 8 11)\n)\n")
                write(joinpath(dir, "owner"), "11\n(\n0 0 0 0 0 0 1 1 1 1 1\n)\n")
                write(joinpath(dir, "neighbour"), "1\n(\n1\n)\n")
                write(joinpath(dir, "boundary"), "1\n(\n    walls\n    {\n        type wall;\n        nFaces 10;\n        startFace 1;\n    }\n)\n")
                skew = FOAM3D_mesh(dir)
                @test skew.cells[1].centre ≈ SVector(0.0, 0.0, 11/28)
                @test skew.cells[1].volume ≈ 7/3
                @test skew.cells[2].centre ≈ SVector(0.0, 0.0, 1.5)
                @test skew.cells[2].volume ≈ 1.0
            end
        end

        # some generators pad the neighbour list to one entry per face with -1: same mesh as the short list
        @testset "FOAM reader accepts a padded neighbour list" begin
            quiet(f) = redirect_stdout(f, devnull)
            ref = quiet(() -> FOAM3D_mesh(foam_cavity, scale=0.001))
            owner = quiet(() -> XCALibre.FoamMesh.read_owner(joinpath(foam_cavity, "owner"), Int, Float64))
            neighbour = quiet(() -> XCALibre.FoamMesh.read_neighbour(joinpath(foam_cavity, "neighbour"), Int, Float64))
            n_faces, n_ifaces = length(owner), length(neighbour)
            padded = vcat(neighbour .- 1, fill(-1, n_faces - n_ifaces)) # zero-based labels as in the file
            header(format, arch) = "FoamFile\n{\n    version     2.0;\n    format      $format;\n    $(arch)class       labelList;\n    location    \"constant/polyMesh\";\n    object      neighbour;\n}\n\n"
            function padded_copy(write_neighbour)
                dir = mktempdir()
                foreach(n -> Base.cp(joinpath(foam_cavity, n), joinpath(dir, n)), ("points", "faces", "owner", "boundary"))
                open(write_neighbour, joinpath(dir, "neighbour"), "w")
                dir
            end
            ascii = padded_copy(io -> (print(io, header("ascii", ""), n_faces, "\n(\n"); foreach(v -> println(io, v), padded); print(io, ")\n")))
            binary = padded_copy(io -> (print(io, header("binary", "arch        \"LSB;label=32;scalar=64\";\n    "), n_faces, "\n(");
                write(io, Int32.(padded)); print(io, ")\n")))
            for dir ∈ (ascii, binary)
                mesh = quiet(() -> FOAM3D_mesh(dir, scale=0.001))
                @test length(mesh.cells) == length(ref.cells) && length(mesh.faces) == length(ref.faces)
                @test count(f -> f.ownerCells[1] != f.ownerCells[2], mesh.faces) == n_ifaces
                @test mesh.boundary_cellsID == ref.boundary_cellsID && mesh.cell_neighbours == ref.cell_neighbours
                @test [f.ownerCells for f ∈ mesh.faces] == [f.ownerCells for f ∈ ref.faces]
                @test [c.volume for c ∈ mesh.cells] == [c.volume for c ∈ ref.cells]
                @test [b.IDs_range for b ∈ mesh.boundaries] == [b.IDs_range for b ∈ ref.boundaries]
                @test quiet(() -> XCALibre.IOFormats._foam_mesh_matches(dir, XCALibre.IOFormats.FoamLayout(mesh)))
            end
        end

        @testset "OpenFOAM writer: an OpenFOAM mesh comes back in its own order, at its precision, over any files there" begin
            quiet(f) = redirect_stdout(f, devnull)
            mktempdir() do dir
                cd(dir) do
                    mkpath(joinpath("constant", "polyMesh"))
                    foreach(n -> write(joinpath("constant", "polyMesh", n), "sentinel-$n"), ("points", "faces", "owner"))
                    quiet(() -> XCALibre.initialise_writer(OpenFOAM(), foam3))
                    back = quiet(() -> FOAM3D_mesh(joinpath("constant", "polyMesh")))
                    @test getproperty.(back.nodes, :coords) == getproperty.(foam3.nodes, :coords)
                    @test [f.ownerCells for f ∈ back.faces] == [f.ownerCells for f ∈ foam3.faces]
                end
                # in an OpenFOAM case whose polyMesh is the simulation's, the user's files (patch types, zones) stay
                case = mkpath(joinpath(dir, "case", "constant", "polyMesh"))
                foreach(n -> cp(joinpath(foam_cavity, n), joinpath(case, n)), readdir(foam_cavity))
                cd(() -> quiet(() -> XCALibre.initialise_writer(OpenFOAM(), foam3)), joinpath(dir, "case"))
                @test all(n -> read(joinpath(case, n)) == read(joinpath(foam_cavity, n)), readdir(foam_cavity))
            end
        end

        @testset "OpenFOAM patch entries follow foam_patch_type" begin
            entry(bc) = (t = foam_patch_type(bc); (t, XCALibre.IOFormats._foam_values(Val(t), bc)))
            @test entry(InletOutlet(:x, 1.5)) == (:inletOutlet, "\t\tinletValue uniform 1.5;\n\t\tvalue uniform 1.5;\n")
            @test entry(Dirichlet(:x, SVector(1.0, 0.0, 2.0))) == (:fixedValue, "\t\tvalue uniform (1.0 0.0 2.0);\n")
            @test entry(Wall(:x, 0.0)) == entry(Neumann(:x, 0.0)) == (:zeroGradient, "")
        end

        # the all-single (Int32, Float32) mix only adds an interaction check, kept for the polyhedral reader
        @testset "precision options" begin
            @test all(mesh_types_are(reader(file; scale=TF(0.001), integer_type=TI, float_type=TF), TI, TF)
                for (reader, file, TI, TF) ∈ ((UNV2D_mesh, joinpath(TEST_GRIDS, "quad40.unv"), Int64, Float32),
                    (UNV3D_mesh, unv_cavity, Int64, Float32), (FOAM3D_mesh, foam_cavity, Int64, Float32),
                    (FOAM3D_mesh, foam_cavity, Int32, Float32)))
        end

        @testset "index capacity" begin
            M, F, U = XCALibre.Mesh, XCALibre.FoamMesh, XCALibre.UNV3
            @test M._check_index_capacity(Int32, typemax(Int32), "n") && M._with_index_capacity(() -> 7, Int32) == 7
            @test_throws ArgumentError M._check_index_capacity(Int32, Int64(typemax(Int32)) + 1, "n")
            @test_throws ArgumentError M._with_index_capacity(() -> Int32(Int64(2)^40), Int32)
            @test_throws InexactError M._with_index_capacity(() -> Int64(1.5), Int64)
            # totals past typemax(Int32) are refused before any Int32 offset or cursor can wrap
            big = Int64(typemax(Int32)) + 1
            @test_throws ArgumentError F.connect_cell_faces(
                (n_cells=1, n_ifaces=big ÷ 2, n_bfaces=0, face_owner=Int32[], face_neighbour=Int32[]), Int32, Float64)
            @test_throws ArgumentError F.connect_cell_nodes((n_cells=1, face_nodes=Int32[], face_owner=Int32[1],
                face_neighbour=Int32[1], face_nodes_range=[Int32(1):typemax(Int32)], points=[]), Int32, Float64)
            @test_throws ArgumentError U._compute_flat_offsets(Int32[typemax(Int32), 1])
            @test U._compute_flat_offsets(Int32[2, 3])[3] == 5
        end

        @testset "single precision mesh validation, element views, field dimensions" begin
            mesh = FOAM3D_mesh(foam_cavity; scale=Float32(0.001), integer_type=Int32, float_type=Float32)
            c = mesh.cells[1]
            mesh.cells[1] = typeof(c)(c.centre, -abs(c.volume), c.nodes_range, c.faces_range)
            @test !XCALibre.Mesh.float32_representable(mesh)
            @test KernelAbstractions.get_backend(foam3.cells) isa CPU && KernelAbstractions.get_backend(foam3.faces) isa CPU &&
                all(s -> s ∈ propertynames(foam3), (:cells, :faces, :nodes, :cell_volume, :face_area))
            dims(u) = XCALibre.IOFormats._foam_dimensions(u)
            @test [dims(SI.velocity), dims(SI.kinematic_pressure), dims(SI.pressure), dims(SI.temperature), dims(SI.frequency), dims(nothing)] ==
                ["dimensions      [$d];\n" for d ∈ ("0 1 -1 0 0 0 0", "0 2 -2 0 0 0 0", "1 -1 -2 0 0 0 0", "0 0 0 1 0 0 0", "0 0 -1 0 0 0 0", "0 0 0 0 0 0 0")]
        end
    end
end

# NEW SECTION: face orientation, boundary distance, UNV2D geometry (host)
# face normals point out of the owner: decided from each cell's topology, since a test against estimated
# centres fails on skewed or concave cells (10M-cell external-flow hex-dominant mesh: 92 cells whose faces did not close)
function closure_2d(mesh)
    (; cells, cell_faces, cell_nsign, faces, boundary_cellsID) = mesh
    S = [zero(faces[1].normal) for _ ∈ cells]
    nsign_ok = true
    for c ∈ eachindex(cells), k ∈ cells[c].faces_range
        f = cell_faces[k]
        S[c] += cell_nsign[k]*faces[f].normal*faces[f].area
        nsign_ok &= cell_nsign[k] == (faces[f].ownerCells[1] == c ? 1 : -1)
    end
    for (f, c) ∈ enumerate(boundary_cellsID)
        S[c] += faces[f].normal*faces[f].area
    end
    maximum(norm, S), nsign_ok, sum(cell.volume for cell ∈ cells)
end

# polygon area centroid from the ordered cell nodes (shoelace)
function polygon_centroid(ps)
    a, cx, cy = 0.0, 0.0, 0.0
    for i ∈ eachindex(ps)
        p, q = ps[i], ps[mod1(i + 1, length(ps))]
        w = p[1]*q[2] - q[1]*p[2]
        a += w; cx += (p[1] + q[1])*w; cy += (p[2] + q[2])*w
    end
    SVector(cx/(3a), cy/(3a), 0.0), abs(a)/2
end

if TB.name === :cpu
    TRI = test_mesh_2d(16, 12; jitter=0.2, cells=:tri)
    @testset "face orientation" begin
        @testset "concave (dart) 2D cell: node average outside it" begin
            dart = [SVector(0.0, 0.0, 0.0), SVector(1.0, 0.0, 0.0), SVector(0.25, 0.25, 0.0), SVector(0.0, 1.0, 0.0)]
            ccw = [(1, 2), (2, 3), (3, 4), (4, 1)]
            for flips ∈ ([false, false, false, false], [true, false, true, false], [false, true, true, true])
                signs, ok = _outward_edge_signs(dart, [f ? (b, a) : (a, b) for ((a, b), f) ∈ zip(ccw, flips)])
                @test ok && signs == [f ? -1 : 1 for f ∈ flips]
            end
            t = dart[3] - dart[2] # the old centre test takes this edge to point inwards
            @test ((dart[2] + dart[3])/2 - sum(dart)/4) ⋅ SVector(t[2], -t[1], 0.0) < 0
        end

        @testset "concave hex cell of a 0.6M-cell external-flow mesh" begin
            points = [SVector(0, 0, 0),
                SVector(-0.0089874969104024593, 0.0027923340516830264, 0.0025211030796956635),
                SVector(-0.017047568841352723, 0.0042494096300187689, 0.0015223759293256922),
                SVector(-0.014864302935261531, -0.0028370856123865473, 0.0010630023523594545),
                SVector(-0.016525826013901179, 0.0013461526614649832, -0.013549063025014907),
                SVector(-0.010302348133948369, -4.9767604251932385e-05, -0.019751854479047148),
                SVector(-0.0012814099483096086, -0.0017374229369589433, -0.016006173579100391),
                SVector(-0.0088785108228079945, 8.5875796695611406e-05, -0.0079105051097719814)]
            outward = [[1, 2, 3, 4], [3, 5, 6, 4], [7, 1, 4, 6], [7, 8, 2, 1], [2, 8, 5, 3], [7, 6, 5, 8]]
            nodes = [(coords = p,) for p ∈ points]
            geometry(f) = XCALibre.Mesh.face_geometry(nodes, f, sum(points[f])/length(f))
            for flips ∈ (falses(6), BitVector([0, 1, 0, 1, 1, 0]), trues(6))
                fnodes = [fl ? reverse(f) : f for (f, fl) ∈ zip(outward, flips)]
                geo = geometry.(fnodes)
                signs, ok = _outward_face_signs(fnodes, [g[1]*g[2] for g ∈ geo], [g[3] for g ∈ geo])
                @test ok && signs == [fl ? -1 : 1 for fl ∈ flips]
            end
            geo = geometry.(outward)
            @test (geo[6][3] - sum(g[3] for g ∈ geo)/6) ⋅ geo[6][1] < 0 # faces 4-6 are boundary faces: why the old test flipped 6
        end

        @testset "UNV2D_mesh with a dart cell" begin
            unv = read(joinpath(GRIDS, "laplace_unit_3by3.unv"), String)
            node14 = "   3.3333333333333337E-01   3.3333333333333331E-01   0.0000000000000000E+00"
            @test count(node14, unv) == 1
            file = joinpath(mktempdir(), "dart.unv")
            write(file, replace(unv, node14 => "   8.0000000000000002E-02   8.0000000000000002E-02   0.0000000000000000E+00"))
            m = UNV2D_mesh(file)
            closure, nsign_ok, area = closure_2d(m)
            @test closure < 1e-12 && nsign_ok && area ≈ 1.0
            @test all(c -> c.centre ≈ polygon_centroid([m.nodes[n].coords for n ∈ m.cell_nodes[c.nodes_range]])[1], m.cells)
            box = test_mesh_3d(2, 2, 1)
            box.node_coords .= map(x -> x[1] == x[2] == 0.5 ? SVector(0.1, 0.1, x[3]) : x, box.node_coords)
            @test sum(surface_mesh(compute_geometry!(box), :back).cell_volume) ≈ 1.0
        end

        @testset "UNV2D_mesh reads Fortran's D exponents, blank lines and a group without elements" begin
            unv = joinpath(GRIDS, "laplace_unit_3by3.unv")
            file = joinpath(mktempdir(), "fortran.unv")
            group(k, name) = "         $k         0         0         0         0         0         0         0\n$name\n"
            write(file, replace(read(unv, String), r"(\d)E([+-]\d)" => s"\1D\2", "    -1\n    -1\n" => "    -1\n\n    -1\n",
                "upper_wall\n" => "none\n" * group(5, "upper_wall"), r"(\n    -1\n)\z" => SubstitutionString("\n" * group(6, "last") * "    -1\n")))
            a, b = UNV2D_mesh(unv), UNV2D_mesh(file)
            @test a.node_coords == b.node_coords && a.face_ownerCells == b.face_ownerCells && a.boundary_cellsID == b.boundary_cellsID
            @test [p.name => length(p.IDs_range) for p ∈ b.boundaries] ==
                [:left_wall => 3, :none => 0, :upper_wall => 3, :right_wall => 3, :bottom_wall => 3, :last => 0]
        end

        # UNV3D_mesh builds faces in arbitrary node order and relies on orient_faces!
        @testset "orient_faces! restores reversed faces" begin
            mesh = deepcopy(TET)
            reference = [f.normal for f ∈ mesh.faces]
            foreach(f -> reverse!(@view mesh.face_nodes[mesh.faces[f].nodes_range]), 1:7:length(mesh.faces))
            compute_geometry!(orient_faces!(mesh))
            @test all(isapprox(f.normal, n; atol=1e-12) for (f, n) ∈ zip(mesh.faces, reference))
        end
    end

    # boundary delta = distance from the owner centre to the nearest point of the face: (Cf - C)·n when the
    # normal from the centre meets the face, still the true distance on skewed cells (also the wall-function distance)
    @testset "boundary distance" begin
        @testset "unit square face and edges ($TF)" for TF ∈ (Float64, Float32)
            square = [SVector{3,TF}(0, 0, 0), SVector{3,TF}(1, 0, 0), SVector{3,TF}(1, 1, 0), SVector{3,TF}(0, 1, 0)]
            nodes = [(coords = x,) for x ∈ square]
            centre = sum(square)/TF(4)
            dist(p) = boundary_distance(nodes, 1:4, centre, SVector{3,TF}(p...))
            # foot on the face (either side): normal distance; skewed: to the edge x = 1; in the plane beyond a corner
            @test [dist((0.3, 0.6, 0.25)), dist((0.3, 0.6, -0.25)), dist((2.0, 0.5, 0.01)), dist((2.0, 2.0, 0.0))] ≈
                [TF(0.25), TF(0.25), sqrt(TF(1) + TF(1e-4)), sqrt(TF(2))]
            @test dist((0.5, 0.5, 0.0)) == zero(TF) && (@inferred dist((0.3, 0.6, 0.25))) isa TF
            # the boundary delta is that distance, floored at 0.1% of |Cf - C|
            C = SVector{3,TF}(2.0, 0.5, 0.01)
            _, delta, e = weight_delta_e(centre - C, SVector{3,TF}(0, 0, 1), dist(C))
            @test delta ≈ dist(C) && e == SVector{3,TF}(0, 0, 1) # its normal misses the face: no part beside it
            @test weight_delta_e(centre - C, SVector{3,TF}(0, 0, 1), zero(TF))[2] ≈ TF(0.001)*norm(centre - C)
            a, b = SVector{3,TF}(0, 0, 0), SVector{3,TF}(1, 0, 0)
            @test boundary_distance(a, b, SVector{3,TF}(0.4, 0.3, 0)) ≈ TF(0.3) && boundary_distance(a, b, SVector{3,TF}(-0.3, 0.4, 0)) ≈ TF(0.5)
        end

        @testset "every boundary face of $name" for (name, mesh) ∈ (("jittered hexahedra", test_mesh_3d(5, 4, 4; jitter=0.2)),
                ("tetrahedra", TET), ("triangles", TRI))
            (; faces, cells, face_nodes, nodes) = mesh
            nb = length(mesh.boundary_cellsID)
            d(f) = f.centre - cells[f.ownerCells[1]].centre
            if mesh isa Mesh3
                expected = f -> max(boundary_distance(nodes, face_nodes[f.nodes_range], f.centre, cells[f.ownerCells[1]].centre), 0.001*norm(d(f)))
                @test all(faces[i].delta ≈ expected(faces[i]) for i ∈ 1:nb)
                # foot of the normal on the face: (Cf - C)·n
                @test all(isapprox(faces[i].delta, d(faces[i])⋅faces[i].normal; rtol=1e-10) for i ∈ 1:nb)
            end
            @test all(d(f)⋅f.normal - 1e-12 <= f.delta <= norm(d(f)) + 1e-12 && f.delta > 0 for f ∈ faces[1:nb])
            @test all(wall_normal_distance(f) == f.delta for f ∈ faces[1:nb])
        end
    end

    # UNV2D cell centres are area centroids, and the face geometry is built from those final centres
    @testset "UNV2D geometry: $name" for (name, mesh) ∈ (("jittered quads", test_mesh_2d(12, 10; jitter=0.2)), ("triangles", TRI))
        (; cells, faces, nodes, cell_nodes) = mesh
        h = sqrt(sum(c.volume for c ∈ cells)/length(cells))
        refs = [polygon_centroid([nodes[n].coords for n ∈ cell_nodes[c.nodes_range]]) for c ∈ cells]
        @test all(norm(c.centre - r[1]) <= 1e-8h for (c, r) ∈ zip(cells, refs))
        @test all(isapprox(c.volume, r[2]; rtol=1e-8) for (c, r) ∈ zip(cells, refs))
        nb = length(mesh.boundary_cellsID)
        centre(f, i) = cells[f.ownerCells[i]].centre
        internal = faces[nb+1:end]
        @test all(isapprox(f.delta, norm(centre(f, 2) - centre(f, 1)); rtol=1e-10) for f ∈ internal)
        @test all(f.e ≈ (centre(f, 2) - centre(f, 1))/norm(centre(f, 2) - centre(f, 1)) for f ∈ internal)
        d(f) = (f.centre - centre(f, 1))/f.delta # one along the normal, the rest beside it, where the normal from the cell meets the face
        @test all(f.e ≈ d(f) for f ∈ faces[1:nb] if d(f) ⋅ f.normal ≈ 1) && count(f -> d(f) ⋅ f.normal ≈ 1, faces[1:nb]) > 0.9nb
    end
end

# NEW SECTION: cell groups
const CUBE = test_mesh_3d(4, 4, 4) # unit cube, cell centres at 0.125:0.25:0.875
const FAN = Cylinder([0.5, 0.5, 0], [0.5, 0.5, 1], 0.3) # the 4 central cells of each of 4 layers
grouped(mesh) = add_cellgroup!(deepcopy(mesh), :fan, FAN)

@testset "cell groups" begin
    if TB.name === :mpi
        @testset "the partition carries the groups, ghost cells included" begin
            m = getfield(backend_mesh(TB, grouped(CUBE)), :mesh)
            @test m.groups == [:fan] && m.cell_group == [c ∈ FAN for c ∈ m.cell_centre]
        end
    end

    if TB.name === :cpu
        @testset "shapes: inside and outside points, combined shapes and predicates" begin
            p = SVector(0.5, 0.5, 0.5)
            @test p ∈ Box([0, 0, 0], [0.5, 1, 1]) && p + SVector(1e-9, 0, 0) ∉ Box([0, 0, 0], [0.5, 1, 1])
            @test p ∈ Sphere([0.5, 0.5, 0], 0.6) && p ∉ Sphere([0.5, 0.5, 0], 0.4) && p ∈ Sphere([0.5, 0.6], 0.2) # 2D: a disc
            @test p ∈ Rectangle([0, 0], [1, 1]) && p ∉ Rectangle([0.6, 0], [1, 1])
            @test p ∈ Circle([0.5, 0.8], 0.4; inner=0.2) && p ∉ Circle([0.5, 0.6], 0.4; inner=0.2) # an annulus
            @test p ∈ Cylinder([0, 0.5, 0.5], [1, 0.5, 0.5], 0.1) && SVector(1.1, 0.5, 0.5) ∉ Cylinder([0, 0.5, 0.5], [1, 0.5, 0.5], 0.1)
            @test p ∉ Cylinder([0, 0.4, 0.5], [1, 0.4, 0.5], 0.3; inner=0.2)
            cone = Cone([0, 0.5, 0.5], [1, 0.5, 0.5], 0.0, 0.2) # radius 0.1 at x = 0.5
            @test SVector(0.5, 0.59, 0.5) ∈ cone && SVector(0.5, 0.61, 0.5) ∉ cone && SVector(0.9, 0.61, 0.5) ∈ cone
            a, b = Box([0, 0, 0], [0.6, 1, 1]), Box([0.4, 0, 0], [1, 1, 1])
            @test p ∈ a ∩ b && SVector(0.2, 0.5, 0.5) ∈ a ∪ b && SVector(0.2, 0.5, 0.5) ∉ a ∩ b && p ∉ setdiff(a, b)
            @test inside(x -> x[3] > 0.4, p) && !inside(x -> x[3] > 0.6, p)
            @test Box([0, 0, 0], [1, 1, 1]; inside=2.0)(p) == 2.0 # an initial value
        end

        @testset "a group holds the cells whose centre is inside; one group per cell; listing" begin
            m = grouped(CUBE)
            @test cellgroups(m) == [:fan => (cells=16, volume=0.25)] && cellgroup(m, :fan) == findall(c -> c ∈ FAN, m.cell_centre)
            add_cellgroup!(m, :core, setdiff(Box([0, 0, 0], [1, 1, 1]), FAN))
            @test count(==(2), m.cell_group) == 48 && cellgroup_index(m, :core) == 2
            @test_throws "belong to :fan already" add_cellgroup!(m, :more, Sphere([0.5, 0.5, 0.5], 0.3))
            @test_throws "no cell centre lies in" add_cellgroup!(m, :none, Sphere([5, 5, 5], 0.1))
            @test_throws "the mesh has :fan, :core" cellgroup_index(m, :fn)
            m2 = add_cellgroup!(deepcopy(RQ), :disc, Circle([0.5, 0.1], 0.08))
            perm = XCALibre.Mesh._reorder_mesh!(m2, :rcm)
            @test perm !== nothing && m2.cell_group == [c ∈ Circle([0.5, 0.1], 0.08) for c ∈ m2.cell_centre]
        end

        @testset "groups are written as OpenFOAM cellZones, read back, and as a VTK cell array" begin
            m = grouped(CUBE)
            mktempdir() do dir
                cd(dir) do
                    redirect_stdout(devnull) do
                        XCALibre.initialise_writer(OpenFOAM(), m)
                        back = FOAM3D_mesh(joinpath("constant", "polyMesh"))
                        @test back.groups == [:fan] && back.cell_group == m.cell_group
                        w = XCALibre.IOFormats.VTKBinaryWriter(m)
                        @test only(w.cell_arrays).name == "cellgroup" && reinterpret(eltype(m.cell_group),
                            only(w.cell_arrays).bytes) == m.cell_group
                    end
                end
            end
        end
    end
end

# NEW SECTION: face groups and baffles
import XCALibre.Distribute as D
using XCALibre: UNV2, UNV3

# the interior faces between the cells of either side of x = 0.5, up to y = `top`: the plate
between(m, top) = [f for f ∈ length(m.boundary_cellsID)+1:length(m.faces) if m.face_centre[f][2] < top &&
    xor((m.cell_centre[c][1] < 0.5 for c ∈ m.face_ownerCells[f])...)]
plated(mesh; top=2.0) = (m = deepcopy(mesh); add_facegroup!(m, :plate, between(m, top)))
# the sum of the outward face areas of each cell, 0 when it is closed
function open_area(m)
    S = [zero(SVector{3,Float64}) for _ ∈ m.cells]
    for (f, o) ∈ enumerate(m.face_ownerCells)
        S[o[1]] += m.face_normal[f]*m.face_area[f]
        f > length(m.boundary_cellsID) && (S[o[2]] -= m.face_normal[f]*m.face_area[f])
    end
    maximum(norm, S)
end
same_mesh(a, b) = all(k -> k === :face_groups || getfield(a, k) == getfield(b, k), fieldnames(typeof(a)))
side(m) = (φ = ScalarField(m); copyto!(φ.values, [x[1] < 0.5 ? 1.0 : 2.0 for x ∈ Array(m.cell_centre)]); φ)
node_values(m, φ) = (v = NodeView(φ; mesh=m); interpolate!(v); Array(v.result.values))
const PLATED = (d2=test_mesh_2d(8, 6), d3=test_mesh_3d(4, 4, 3), tri=test_mesh_2d(8, 6; cells=:tri))

# two cells side by side, from the groups of a mesh file; faces 1:n are the outer ones, n+1 the one between the cells
function two_cells(dim, groups)
    flat = [(0,0,0), (1,0,0), (2,0,0), (0,1,0), (1,1,0), (2,1,0)]
    if dim == 2
        faces = [[1,2], [2,3], [3,6], [6,5], [5,4], [4,1], [2,5]]
        elements = [UNV2.Element(i, length(n), copy(n)) for (i, n) ∈ enumerate([faces; [[1,2,5,4], [2,3,6,5]]])]
        return UNV2.build_mesh([UNV2.Point(SVector{3,Float64}(p)) for p ∈ flat], elements,
            [UNV2.BoundaryLoader(String(n), 0, collect(f)) for (n, f) ∈ groups], Int, Float64)
    end
    faces = [[1,2,5,4], [2,3,6,5], [7,8,11,10], [8,9,12,11], [1,2,8,7], [2,3,9,8], [4,5,11,10], [5,6,12,11], [1,4,10,7], [3,6,12,9], [2,5,11,8]]
    UNV3.build_mesh([UNV3.Point(SVector{3,Float64}(p)) for p ∈ [flat; [(x, y, 1) for (x, y, _) ∈ flat]]], [UNV3.Face(i, 4, n) for (i, n) ∈ enumerate(faces)],
        [UNV3.Cell_UNV(i, 8, n) for (i, n) ∈ enumerate([[1,2,5,4,7,8,11,10], [2,3,6,5,8,9,12,11]])],
        [UNV3.BoundaryElement(String(n), 0, collect(f)) for (n, f) ∈ groups], Int, Float64)
end

TB.name === :cpu && @testset "named faces of a mesh file, $(dim)D" for (dim, n) ∈ ((2, 6), (3, 10))
    plain, named = two_cells(dim, [:walls => 1:n]), two_cells(dim, [:walls => 1:n, :shared => [n+1]])
    @test same_mesh(plain, named) && open_area(named) < 1e-12
    @test facegroups(named) == [:shared => (faces=1, area=1.0)] && facegroup(named, :shared) == [n + 1]
    mixed = two_cells(dim, [:walls => 1:n-1, :plate => [n, n+1]])
    @test [b.name => length(b.IDs_range) for b ∈ mixed.boundaries] == [:walls => n - 1, :plate => 1]
    bcs(names...) = (T=[Dirichlet(name, 1.0) for name ∈ names],)
    @test_throws "add_baffle(mesh, :plate)" bind_patches(bcs(:walls, :plate), mixed)
    @test_throws "add_baffle(mesh, :shared)" bind_patches(bcs(:walls, :shared), named)
    m = add_baffle(mixed, :plate)
    @test [b.IDs_range for b ∈ m.boundaries] == [1:n-1, n:n+2] && isempty(m.face_groups) && open_area(m) < 1e-12
    @test length(bind_patches(bcs(:walls, :plate), m).T) == 2 && all(isempty, m.cell_faces_range)
    @test_throws "1 outer faces of the mesh are in no group" two_cells(dim, [:walls => 1:n-1])
    @test_throws "in group :walls already" two_cells(dim, [:walls => 1:n, :inlet => [n]])
end

TB.name === :cpu && @testset "face groups are labels: one per face, listed, kept by every copy of the mesh" begin
    m = plated(PLATED.d3; top=0.5)
    faces, centres(m) = facegroup(m, :plate), sort(m.face_centre[facegroup(m, :plate)])
    @test facegroups(m) == [:plate => (faces=6, area=0.5)] && same_mesh(m, PLATED.d3)
    thin = add_facegroup!(deepcopy(PLATED.d3), :plate, Box([0.49, 0, 0], [0.51, 0.5, 1]))
    @test facegroup(thin, :plate) == faces
    @test_throws "belong to :plate already" add_facegroup!(m, :other, faces[1:2])
    @test_throws "exists already" add_facegroup!(m, :plate, faces)
    @test_throws "it takes interior faces" add_facegroup!(m, :outer, [1])
    @test_throws "no interior face has its centre in Sphere" add_facegroup!(m, :none, Sphere([5, 5, 5], 0.1))
    @test_throws "the mesh has :plate" add_baffle(m, :plte)
    @test_throws "before connecting" add_baffle(connect(m, [(:left, :right)]), :plate)
    @test facegroup(XCALibre.Mesh.convert_mesh_float(m, Float32), :plate) == faces
    long = plated(RQ)
    @test XCALibre.Mesh._reorder_mesh!(deepcopy(long), :rcm) !== nothing && centres(reorder_mesh!(deepcopy(long))) == centres(long)
    parts = D.decompose(m, 3)
    @test sort(reduce(vcat, [centres(dm.mesh) for dm ∈ parts])) ⊇ centres(m) && sum(dm -> only(facegroups(dm))[2].faces, parts) == 6
    @test_throws "before distributing it" add_baffle(parts[1], :plate)
    back = D._read_part_file(D._write_xdm(joinpath(mktempdir(), "p.xdm"), parts[1].mesh, parts[1]), 3)
    @test back.mesh.face_groups == parts[1].mesh.face_groups
end

TB.name === :cpu && @testset "OpenFOAM faceZones and cellZones, ascii and binary, are face and cell groups" begin
    m = add_facegroup!(plated(grouped(CUBE)), :lid, Box([0, 0.7, 0], [0.4, 0.8, 1]))
    cd(mktempdir()) do
        poly = joinpath("constant", "polyMesh")
        read_back() = redirect_stdout(() -> FOAM3D_mesh(poly), devnull)
        redirect_stdout(() -> XCALibre.initialise_writer(OpenFOAM(), m), devnull)
        back = read_back()
        @test facegroups(back) == facegroups(m) && cellgroups(back) == cellgroups(m)
        @test all(g -> back.face_centre[facegroup(back, g)] ≈ m.face_centre[facegroup(m, g)], (:plate, :lid))
        @test open_area(add_baffle(back, :plate)) < 1e-12
        nb, nf = length(back.boundary_cellsID), length(back.faces)
        # OpenFOAM counts from 0, the interior faces first; `1:n` are faces of the first patch, `inner` interior ones
        foam(f) = f > nb ? f - nb - 1 : f + nf - nb - 1
        inner = facegroup(back, :plate)[1:3]
        list(io, binary, v, long) = (print(io, length(v), "("); binary ? write(io, (long ? Int64 : Int32).(v)) : join(io, v, ' '); print(io, ")"))
        function write_file(file, kind, zones, binary; long=false)
            open(joinpath(poly, file), "w") do io
                println(io, "FoamFile\n{\n format $(binary ? "binary" : "ascii"); arch \"LSB;label=$(long ? 64 : 32);scalar=64\";\n}\n// * * //\n$(length(zones))\n(")
                for (name, v) ∈ zones
                    print(io, name, " // a (comment}\n{ type $(kind)Zone; ", long ? "flipMap List<bool> $(length(v)){1};\n" : "",
                        "$(kind)Labels List<label> "); list(io, binary, v, long)
                    println(io, ";\n}")
                end
                println(io, ")")
            end
        end
        for binary ∈ (false, true), long ∈ (false, true)
            write_file("cellZones", "cell", [:rotor => [3, 0], :none => Int[]], binary; long)
            write_file("faceZones", "face", [:mixed => foam.([1; inner[1:2]]), :outer => foam.([2, 3]), :none => Int[], :one => foam.(inner[3:3])], binary; long)
            z = read_back()
            @test z.groups == [:rotor, :none] && cellgroup(z, :rotor) == [1, 4] && isempty(cellgroup(z, :none))
            @test first.(z.face_groups) == [:mixed, :one] && facegroup(z, :mixed) == inner[1:2] && facegroup(z, :one) == inner[3:3]
        end
        write_file("faceZones", "face", [:a => foam.(inner), :b => foam.(inner[1:1])], false)
        @test_throws "belong to :a already" read_back()
        write_file("faceZones", "face", [:a => [nf]], false)
        @test_throws "lists faces the mesh does not have" read_back()
        write(joinpath(poly, "faceZones"), "FoamFile{format ascii;}\n1\n(a\n{type faceZone; faceLabels List<label> 3(1 2")
        @test_throws "cut short" read_back()
    end
end

TB.name === :cpu && @testset "two baffles that meet: groups renumbered, written and read back" begin
    # the other group follows the faces the baffle moves; a baffled mesh is written and read as any other
    both = add_baffle(add_facegroup!(plated(PLATED.d3; top=0.5), :shelf, Box([0, 0.49, 0], [0.4, 0.51, 1])), :plate)
    @test length(facegroup(both, :shelf)) == 6 && all(f -> f > length(both.boundary_cellsID) && both.face_centre[f][2] ≈ 0.5, facegroup(both, :shelf))
    again = add_baffle(both, :shelf) # meets the plate in a corner
    @test open_area(again) < 1e-12 && length(again.boundary_cellsID) == length(both.boundary_cellsID) + 12
    cd(mktempdir()) do
        back = redirect_stdout(() -> (XCALibre.initialise_writer(OpenFOAM(), again); FOAM3D_mesh(joinpath("constant", "polyMesh"))), devnull)
        @test [b.IDs_range for b ∈ back.boundaries] == [b.IDs_range for b ∈ again.boundaries] && length(back.nodes) == length(again.nodes) &&
            back.cell_volume ≈ again.cell_volume && open_area(back) < 1e-12
    end
end

TB.name === :cpu && @testset "a baffle, $name: closed cells, both sides in the patch, nodes apart but on its free edge" for (name, mesh) ∈ pairs(PLATED)
    for (top, free) ∈ ((2.0, 0), (0.6, name === :d3 ? 4 : 1))
        named = plated(mesh; top)
        m, plate = add_baffle(named, :plate), facegroup(named, :plate)
        on = m.boundaries[end].IDs_range
        @test m.boundaries[end].name === :plate && length(on) == 2length(plate) && length(m.faces) == length(mesh.faces) + length(plate)
        @test open_area(m) < 1e-12 && m.cell_volume == mesh.cell_volume && m.cell_centre == mesh.cell_centre
        @test sort(m.face_centre[on]) == sort(repeat(mesh.face_centre[plate], 2)) && norm(sum(m.face_normal[on])) < 1e-12
        @test all(f -> (m.face_centre[f] - m.cell_centre[m.boundary_cellsID[f]]) ⋅ m.face_normal[f] > 0, on)
        # stored geometry is what the nodes and orientation give
        again = XCALibre.Mesh.compute_geometry!(deepcopy(m))
        @test all(k -> all(isapprox.(getfield(m, k), getfield(again, k); atol=1e-12)), (:face_normal, :face_delta, :face_weight, :face_e, :face_centre))
        touched = unique(reduce(vcat, [mesh.face_nodes[mesh.face_nodes_range[f]] for f ∈ plate]))
        @test length(m.nodes) == length(mesh.nodes) + length(touched) - free
        @test count(v -> v ∉ (1.0, 2.0), node_values(m, side(m))) == (top > 1 ? 0 : count(v -> v ∉ (1.0, 2.0), node_values(mesh, side(mesh))) - length(touched) + free)
    end
end

@testset "a plate that cuts the domain: each side solved alone, node values apart, on ranks that hold both sides" begin
    m = backend_mesh(TB, add_baffle(plated(test_mesh_2d(8, 6; jitter=0.1)), :plate))
    if is_distributed(TB) # rows of cells: every rank has cells on both sides
        n = D.MPI.Comm_size(TB.comm)
        m = D._migrate(m, [clamp(floor(Int, n*x[2]), 0, n - 1) for x ∈ m.cell_centre[1:m.partition.n_owned]])
    end
    nodes = node_values(m, side(m))
    @test all(v -> v ≈ 1 || v ≈ 2 || v == 0, nodes) # 0: a node of ghost cells only
    model, config, kw = conduction_case(; transient=false, mesh=m, iterations=40)
    T = [Dirichlet(:left, 10.0), Dirichlet(:right, 20.0), Zerogradient(:bottom), Zerogradient(:top), Zerogradient(:plate)]
    sim = run!(Simulation(model, Configuration(; config.solvers, config.schemes, boundaries=(; T)); kw...))
    @test host_cells(TB, m, sim[:T]) ≈ 10 .* host_cells(TB, m, side(m)) rtol=1e-6
end

TB.name === :mpi && @testset "face groups and nodes follow a repartition that cuts a chain of cells around a node: $name" for
        (name, serial) ∈ ((; plate=add_baffle(plated(PLATED.d2; top=0.6), :plate), none=PLATED.d2, solid=add_baffle(plated(PLATED.d3; top=0.6), :plate)) |> pairs)
    serial = add_facegroup!(deepcopy(serial), :one, [length(serial.faces)]) # no face of it on some ranks
    serial = add_facegroup!(serial, :lid, setdiff(findall(x -> x[2] ≈ 0.5, serial.face_centre), [length(serial.faces)]))
    m = backend_mesh(TB, serial)
    n = D.MPI.Comm_size(TB.comm)
    # checkerboard: every chain around a node leaves the rank
    dest(x) = mod(sum(floor.(Int, x.*(length(serial.boundaries) > 5 ? (4, 4, 3) : (8, 6, 1)))), n)
    moved = D._migrate(m, [dest(x) for x ∈ m.cell_centre[1:m.partition.n_owned]])
    total(m) = [D.MPI.Allreduce(g.faces, +, TB.comm) for (_, g) ∈ facegroups(m)]
    @test total(m) == total(moved) == [1, length(facegroup(serial, :lid))] && all(f -> moved.face_centre[f][2] ≈ 0.5, facegroup(moved.mesh, :lid))
    # a rank holds a node once: as many nodes as the serial mesh has around the cells it was given
    held = unique(n for c ∈ moved.orig_cells[1:moved.partition.n_owned] for n ∈ serial.cell_nodes[serial.cell_nodes_range[c]])
    @test length(moved.node_coords) == length(held)
    # and the node values are the serial ones
    φ, ψ = ScalarField(moved), ScalarField(serial)
    copyto!(φ.values, moved.orig_cells); copyto!(ψ.values, 1:length(serial.cells))
    by_cell(m, v, cells) = [sort([(m.node_coords[n], round(v[n]; digits=8)) for n ∈ m.cell_nodes[m.cell_nodes_range[c]]]) for c ∈ cells]
    # written per rank and read back, faces between ranks included
    if serial isa Mesh3
        dir = shared_dir(TB)
        back = redirect_stdout(devnull) do
            cd(() -> XCALibre.initialise_writer(OpenFOAM(), moved), dir)
            D.distribute(D.FOAMCase(dir); comm=TB.comm)
        end
        @test total(back) == total(m) && first.(facegroups(back)) == [:one, :lid] && all(f -> back.face_centre[f][2] ≈ 0.5, facegroup(back.mesh, :lid)) &&
            length(facegroup(back.mesh, :lid)) == length(facegroup(moved.mesh, :lid))
        again = D._migrate(back, [dest(x + SVector(0.25, 0, 0)) for x ∈ back.cell_centre[1:back.partition.n_owned]])
        @test total(again) == total(m)
    end
    @test by_cell(moved, node_values(moved, φ), 1:moved.partition.n_owned) == by_cell(serial, node_values(serial, ψ), moved.orig_cells[1:moved.partition.n_owned])
end
