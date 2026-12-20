export gather

# NEW SECTION: gather (rank-0 reconstruction in original cell order)

function _gather_owned(vals, dmesh, comm, root)
    part = dmesh.partition
    n = part.n_owned
    v = Array(view(vals, 1:n)) # host stage: device buffers must never reach MPI collectives
    ids = Array(view(dmesh.orig_cells, 1:n))
    counts = MPI.Gather(Int32(n), comm; root)
    if MPI.Comm_rank(comm) == root
        N = Int(sum(counts))
        allv = MPI.Gatherv!(v, MPI.VBuffer(similar(v, N), counts), comm; root)
        allids = MPI.Gatherv!(ids, MPI.VBuffer(similar(ids, N), counts), comm; root)
        out = similar(allv)
        out[allids] .= allv
        out
    else
        MPI.Gatherv!(v, nothing, comm; root)
        MPI.Gatherv!(ids, nothing, comm; root)
        nothing
    end
end

"""
    gather(field, dmesh; comm=dmesh.comm, root=0)

Gather a distributed field to `root` in ORIGINAL (pre-partition) cell order.
Returns a `Vector` (ScalarField) or `(x, y, z)` NamedTuple of Vectors (VectorField)
on `root`, `nothing` on other ranks.
"""
gather(f::ScalarField, dmesh::DistributedMesh; comm=getfield(dmesh, :comm), root=0) =
    _gather_owned(f.values, dmesh, comm, root)
gather(f::VectorField, dmesh::DistributedMesh; comm=getfield(dmesh, :comm), root=0) = (;
    x=_gather_owned(f.x.values, dmesh, comm, root),
    y=_gather_owned(f.y.values, dmesh, comm, root),
    z=_gather_owned(f.z.values, dmesh, comm, root))

# NEW SECTION: decomposed OpenFOAM writer (processor<rank>/ per rank)

# the owned cells as a decomposed OpenFOAM case: the faces to a ghost cell form one processor patch per neighbour rank
function IOFormats.FoamLayout(dm::DistributedMesh)
    m = _host_mesh(getfield(dm, :mesh))
    rank = dm.partition.rank
    nb, nf = length(m.boundary_cellsID), length(m.face_area)
    isproc = falses(nf)
    foreach(pp -> isproc[pp.faces] .= true, dm.procs)
    patches = [[(name=String(b.name), faces=Int(first(b.IDs_range)):Int(last(b.IDs_range)), type="patch", index=i, extra="")
        for (i, b) ∈ enumerate(m.boundaries)];
        [(name="procBoundary$(rank)to$(pp.neighbour)", faces=Int.(pp.faces), type="processor", index=0,
            extra="\n    inGroups        1(processor);\n    matchTolerance  0.0001;\n    transform       unknown;" *
                "\n    myProcNo        $rank;\n    neighbProcNo    $(pp.neighbour);") for pp ∈ dm.procs]]
    # points: only nodes of faces (the far nodes of ghost cells stay unwritten)
    points = sort!(unique(m.face_nodes[j] for r ∈ m.face_nodes_range for j ∈ r))
    IOFormats.FoamLayout(m, dm.partition.n_owned, [f for f ∈ nb+1:nf if !isproc[f]], patches, points)
end

function initialise_writer(::OpenFOAM, dm::DistributedMesh)
    rank = dm.partition.rank
    rank == 0 && touch("XCALibre.foam")
    l = IOFormats.FoamLayout(dm)
    dir = "processor$rank"
    IOFormats.write_foam_mesh(dir, l)
    # original cell ids, so reconstructPar and distribute(FOAMCase) recover the undecomposed order
    I = IOFormats._int(l)
    open(joinpath(dir, "constant", "polyMesh", "cellProcAddressing"), "w") do io
        write(io, _foam_header("labelList", "constant/polyMesh", "cellProcAddressing"; label=8sizeof(I)))
        _bin_list(io, I.(Array(dm.orig_cells)[1:l.n_cells] .- 1))
    end
    IOFormats.FoamWriter(l, dir)
end

# VTK in a distributed run: binary pieces of the owned cells and a .pvtu, whatever `binary` says
initialise_writer(::VTK, dm::DistributedMesh) =
    VTKBinaryWriter(dm.mesh, dm.partition.n_owned; rank=dm.partition.rank, parts=dm.partition.nranks)

# NEW SECTION: checkpoints and restart from decomposed output

Driver.checkpoint_layout(dm::DistributedMesh) = IOFormats.FoamLayout(getfield(dm, :mesh))
Driver.checkpoint_parts(dm::DistributedMesh) =
    ("processor$(dm.partition.rank)", ["processor$r" for r ∈ 0:dm.partition.nranks-1])
Driver.global_numbers(dm::DistributedMesh) = (cells=Array(dm.orig_cells), faces=Array(dm.orig_faces))

function _read_uniform_time(path)
    txt = read(path, String)
    get(key) = parse(Float64, match(Regex("\\b$key\\s+([^;\\s]+);"), txt)[1])
    (step=Int(get("index")), time=get("value"), dt=get("deltaT"))
end

# owned cell values (then ghosts exchanged) or face values in written face order, a flipped face negated
function Driver.read_output!(dm::DistributedMesh, dir, fields; cell)
    comm = getfield(dm, :comm)
    have = count(((name, _),) -> isfile(joinpath(dir, String(name))), fields)
    counts = MPI.Allgather(have, comm)
    allequal(counts) || error("restart: $dir holds $have of the fields, other ranks $(join(unique(counts), " or "))")
    cell && have == 0 && error("restart: $dir holds none of the fields of this simulation")
    read = _on_all_ranks(comm, "restart") do
        l = IOFormats.FoamLayout(dm)
        filter(fields) do (name, f)
            path = joinpath(dir, String(name))
            isfile(path) && (cell ? f isa Union{ScalarField,VectorField} : f isa FaceScalarField) || return false
            comps = IOFormats.read_foam_field(path, Float64, length(Fields.parts(f)), l; cell, oriented=true)
            foreach((c, v) -> copyto!(view(c.values, 1:length(v)), v), Fields.parts(f), comps)
            true
        end
    end
    cell && foreach(((_, f),) -> exchange!(dm, f), read)
    (; _read_uniform_time(joinpath(dir, "uniform", "time"))..., read=Set{Symbol}(first.(read)))
end
