export gather, PFOAMWriter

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

# NEW SECTION: decomposed OpenFOAM writer (processor<rank>/ per rank, OpenFOAM binary)

# faces are written internal (owned-owned), physical patches, processor patches; `flip` marks a
# processor face whose stored owner is a ghost, written reversed so its normal leaves the owned cell
struct PFOAMWriter
    dir::String                 # processor<rank>
    order::Vector{Int}          # local face ids in written order
    flip::BitVector             # per written face
    n_internal::Int
    flux::Base.RefValue{Any}    # face flux attached by the solver, written as phi
    clock::Base.RefValue{Any}   # the run's clock, whose dt is written to uniform/time
end

_label(x) = x <= typemax(Int32) ? Int32(x) : error("OpenFOAM binary output uses 32-bit labels; $x does not fit")

function _pface_order(dmesh, nfaces)
    n_owned = dmesh.partition.n_owned
    nb = length(dmesh.mesh.boundary_cellsID)
    isproc = falses(nfaces)
    for pp ∈ dmesh.procs, f ∈ pp.faces
        isproc[f] = true
    end
    internal = [f for f ∈ nb+1:nfaces if !isproc[f]]
    procf = reduce(vcat, (Int.(pp.faces) for pp ∈ dmesh.procs); init=Int[])
    internal, nb, procf
end

function _written_faces(dmesh, faces)
    internal, nb, procf = _pface_order(dmesh, length(faces))
    n_owned = dmesh.partition.n_owned
    order = vcat(internal, 1:nb, procf)
    flip = BitVector([k > length(internal) + nb && faces[f].ownerCells[1] > n_owned for (k, f) ∈ enumerate(order)])
    order, flip, length(internal), nb
end

# points: only nodes referenced by faces (ghost-cell far-side nodes stay unwritten)
function _written_nodes(faces, face_nodes, n)
    used = falses(n)
    for face ∈ faces, j ∈ face.nodes_range
        used[face_nodes[j]] = true
    end
    used
end

function initialise_writer(format::OpenFOAM, dmesh::DistributedMesh)
    mesh = dmesh.mesh
    mesh isa Mesh3 || error("The OpenFOAM format can only be used for 3D simulations. Use `output=VTK()` instead.")
    rank = dmesh.partition.rank
    rank == 0 && touch("XCALibre.foam")
    dir = "processor$rank"
    polyMeshDir = mkpath(joinpath(dir, "constant", "polyMesh"))

    backend = _get_backend(mesh)
    nodes = get_data(mesh.nodes, backend)
    faces = get_data(mesh.faces, backend)
    face_nodes = get_data(mesh.face_nodes, backend)
    boundaries = get_data(mesh.boundaries, backend)
    n_owned = dmesh.partition.n_owned

    order, flip, ni, nb = _written_faces(dmesh, faces)
    internal = view(order, 1:ni)

    used = _written_nodes(faces, face_nodes, length(nodes))
    n2c = cumsum(used)
    open(joinpath(polyMeshDir, "points"), "w") do io
        write(io, _foam_header("vectorField", "constant/polyMesh", "points"))
        _bin_list(io, [SVector{3,Float64}(n.coords) for (i, n) ∈ enumerate(nodes) if used[i]])
    end

    # faceCompactList: offsets then zero-based point labels
    offsets, labels = Int32[0], Int32[]
    for (k, f) ∈ enumerate(order)
        ids = [_label(n2c[face_nodes[j]] - 1) for j ∈ faces[f].nodes_range]
        flip[k] && reverse!(ids)
        append!(labels, ids)
        push!(offsets, _label(length(labels)))
    end
    open(joinpath(polyMeshDir, "faces"), "w") do io
        write(io, _foam_header("faceCompactList", "constant/polyMesh", "faces"))
        _bin_list(io, offsets)
        _bin_list(io, labels)
    end

    owner = Int32[_label(faces[f].ownerCells[flip[k] ? 2 : 1] - 1) for (k, f) ∈ enumerate(order)]
    note = "nPoints: $(Int(sum(used))) nCells: $n_owned nFaces: $(length(order)) nInternalFaces: $ni"
    open(joinpath(polyMeshDir, "owner"), "w") do io
        write(io, replace(_foam_header("labelList", "constant/polyMesh", "owner"),
            "    class" => "    note        \"$note\";\n    class"))
        _bin_list(io, owner)
    end
    open(joinpath(polyMeshDir, "neighbour"), "w") do io
        write(io, _foam_header("labelList", "constant/polyMesh", "neighbour"))
        _bin_list(io, Int32[_label(faces[f].ownerCells[2] - 1) for f ∈ internal])
    end

    open(joinpath(polyMeshDir, "boundary"), "w") do io
        println(io, _foam_header("polyBoundaryMesh", "constant/polyMesh", "boundary"; binary=false))
        println(io, length(boundaries) + length(dmesh.procs))
        println(io, "(")
        for b ∈ boundaries
            # first() (not [1]) so a patch with 0 local faces still yields its offset
            write(io, """
            $(b.name)
            {
                type            patch;
                nFaces          $(length(b.IDs_range));
                startFace       $(ni + first(b.IDs_range) - 1);
            }
            """)
        end
        start = ni + nb
        for pp ∈ dmesh.procs
            write(io, """
            procBoundary$(rank)to$(pp.neighbour)
            {
                type            processor;
                inGroups        1(processor);
                nFaces          $(length(pp.faces));
                startFace       $start;
                matchTolerance  0.0001;
                transform       unknown;
                myProcNo        $rank;
                neighbProcNo    $(pp.neighbour);
            }
            """)
            start += length(pp.faces)
        end
        println(io, ")")
    end

    # original cell ids, so reconstructPar and distribute(FOAMCase) recover the undecomposed order
    open(joinpath(polyMeshDir, "cellProcAddressing"), "w") do io
        write(io, _foam_header("labelList", "constant/polyMesh", "cellProcAddressing"))
        _bin_list(io, Int32[_label(c - 1) for c ∈ view(dmesh.orig_cells, 1:n_owned)])
    end

    PFOAMWriter(dir, order, flip, ni, Ref{Any}(nothing), Ref{Any}(nothing))
end

attach_state!(w::PFOAMWriter, mdotf, clock; units=nothing) = (w.flux[] = (; field=mdotf, units); w.clock[] = clock; nothing)

# NEW SECTION: writer dispatch (the driver's Output calls initialise_writer/write_results)

# VTK in a distributed run: binary pieces of the owned cells and a .pvtu, whatever `binary` says
initialise_writer(::VTK, dm::DistributedMesh) =
    VTKBinaryWriter(dm.mesh, dm.partition.n_owned; rank=dm.partition.rank, parts=dm.partition.nranks)

# NEW SECTION: field output

_proc_patch_value(::ScalarField) = "uniform 0"
_proc_patch_value(::VectorField) = "uniform (0 0 0)"

_host_values(f::ScalarField, backend) = Float64.(copy_scalarfield_to_cpu(f.values, backend))
function _host_values(f::VectorField, backend)
    x, y, z = copy_to_cpu(f.x.values, f.y.values, f.z.values, backend)
    [SVector{3,Float64}(x[i], y[i], z[i]) for i ∈ eachindex(x)]
end

function write_results(iteration::TI, time, dmesh::DistributedMesh, w::PFOAMWriter,
        BCs, args...; suffix=nothing) where TI
    timedir = IOFormats.foam_time_directory(iteration, time)
    timedirpath = mkpath(joinpath(w.dir, timedir))
    mesh = dmesh.mesh
    rank = dmesh.partition.rank
    n_owned = dmesh.partition.n_owned
    backend = _get_backend(mesh)
    boundaries_cpu = get_data(mesh.boundaries, backend)

    cells, points = IOFormats.by_location(args)
    if !isempty(points)
        used = _written_nodes(get_data(mesh.faces, backend), get_data(mesh.face_nodes, backend), length(mesh.nodes))
        procs = ["procBoundary$(rank)to$(pp.neighbour)" for pp ∈ dmesh.procs]
        for a ∈ points
            label = a[1]
            IOFormats.point_field(joinpath(timedirpath, label), label, IOFormats.node_values(a[2])[used], timedir, IOFormats._written_units(a),
                [b.name for b ∈ boundaries_cpu]; binary=true, processors=procs)
        end
    end
    for a ∈ cells
        label, field = a[1], a[2]
        isscalar = field isa ScalarField
        isscalar || field isa VectorField || throw("""
        Input data should be a ScalarField or VectorField e.g. ("U", U)
        """)
        open(joinpath(timedirpath, label), "w") do io
            write(io, _foam_header(isscalar ? "volScalarField" : "volVectorField", "$timedir", label))
            write(io, IOFormats._foam_dimensions(IOFormats._written_units(a)))
            write(io, "internalField   nonuniform List<$(isscalar ? "scalar" : "vector")>")
            _bin_list(io, _host_values(field, backend)[1:n_owned])
            println(io, ";")
            println(io, "boundaryField")
            println(io, "{")
            fieldBCs = suffix == "" ? IOFormats._postprocess_bcs(BCs, label, field, boundaries_cpu) :
                IOFormats._field_bcs(BCs, label, boundaries_cpu)
            IOFormats._write_patch_entries(io, fieldBCs, boundaries_cpu)
            # ponytail: proc-patch values written as uniform zero; ParaView's decomposed
            # reader ignores them — write real ghost values if OF utilities ever need them
            for pp ∈ dmesh.procs
                println(io, "\tprocBoundary$(rank)to$(pp.neighbour)")
                println(io, """
                \t{
                \t\ttype processor;
                \t\tvalue $(_proc_patch_value(field));
                \t}
                """)
            end
            println(io, "}")
        end
    end
    suffix == "" && return nothing # post-processed fields: phi and time were written with the fields
    w.flux[] === nothing || _write_phi(joinpath(timedirpath, "phi"), timedir, dmesh, w, backend)
    w.clock[] === nothing || _write_uniform_time(timedirpath, timedir, iteration, time, w.clock[].dt)
end

# monitor fields go to the processor directories next to the fields, with the patch types the serial
# OpenFOAM writer gives them
IOFormats.postprocess_suffix(::PFOAMWriter) = ""

# the loop position a restart resumes from, in OpenFOAM's own uniform/time dictionary
function _write_uniform_time(timedirpath, timedir, iteration, time, dt)
    open(joinpath(mkpath(joinpath(timedirpath, "uniform")), "time"), "w") do io
        write(io, _foam_header("dictionary", "$timedir/uniform", "time"; binary=false))
        println(io, @sprintf("value           %.17g;", something(time, iteration)))
        println(io, "name            \"$timedir\";")
        println(io, "index           $iteration;")
        println(io, @sprintf("deltaT          %.17g;", dt))
    end
end

# face flux in written face order; a flipped processor face carries the opposite sign
function _write_phi(path, timedir, dmesh, w, backend)
    v = Float64.(copy_scalarfield_to_cpu(w.flux[].field.values, backend))
    vals = [w.flip[k] ? -v[f] : v[f] for (k, f) ∈ enumerate(w.order)]
    boundaries = get_data(dmesh.mesh.boundaries, backend)
    nb = length(dmesh.mesh.boundary_cellsID)
    rank = dmesh.partition.rank
    open(path, "w") do io
        write(io, _foam_header("surfaceScalarField", timedir, "phi"))
        write(io, IOFormats._foam_dimensions(w.flux[].units))
        write(io, "internalField   nonuniform List<scalar>")
        _bin_list(io, vals[1:w.n_internal])
        println(io, ";")
        println(io, "boundaryField")
        println(io, "{")
        patch(name, type, r) = (println(io, "\t$name\n\t{\n\t\ttype $type;");
            write(io, "\t\tvalue nonuniform List<scalar>"); _bin_list(io, vals[r]); println(io, ";\n\t}"))
        for b ∈ boundaries
            patch(b.name, "calculated", w.n_internal .+ b.IDs_range)
        end
        start = w.n_internal + nb
        for pp ∈ dmesh.procs
            patch("procBoundary$(rank)to$(pp.neighbour)", "processor", start+1:start+length(pp.faces))
            start += length(pp.faces)
        end
        println(io, "}")
    end
end

# NEW SECTION: checkpoints and restart from decomposed output

# a rank's part of a checkpoint is its local mesh, ghost cells included: whole arrays come back as written
IOFormats.FoamLayout(dm::DistributedMesh) = IOFormats.FoamLayout(getfield(dm, :mesh))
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
    n = dm.partition.n_owned
    comm = getfield(dm, :comm)
    have = count(((name, _),) -> isfile(joinpath(dir, String(name))), fields)
    counts = MPI.Allgather(have, comm)
    allequal(counts) || error("restart: $dir holds $have of the fields, other ranks $(join(unique(counts), " or "))")
    cell && have == 0 && error("restart: $dir holds none of the fields of this simulation")
    read = _on_all_ranks(comm, "restart") do
        faces = get_data(dm.mesh.faces, _get_backend(dm.mesh))
        order, flip, _, _ = _written_faces(dm, faces)
        filter(fields) do (name, f)
            path = joinpath(dir, String(name))
            isfile(path) || return false
            if cell && f isa Union{ScalarField,VectorField}
                v = _read_foam_lists(path, f isa ScalarField ? Float64 : SVector{3,Float64})[1]
                length(v) == n || error("restart: $path holds $(length(v)) cells, this rank owns $n")
                comps = f isa ScalarField ? (f.values,) : (f.x.values, f.y.values, f.z.values)
                for (i, c) ∈ enumerate(comps)
                    copyto!(view(c, 1:n), eltype(c)[x[i] for x ∈ v])
                end
                true
            elseif !cell && f isa FaceScalarField
                vals = reduce(vcat, _read_foam_lists(path, Float64))
                length(vals) == length(order) || error("restart: $path holds $(length(vals)) faces, this rank has $(length(order))")
                host = zeros(eltype(f.values), length(faces))
                foreach(((k, i),) -> host[i] = flip[k] ? -vals[k] : vals[k], enumerate(order))
                copyto!(f.values, host)
                true
            else
                false
            end
        end
    end
    cell && foreach(((_, f),) -> exchange!(dm, f), read)
    (; _read_uniform_time(joinpath(dir, "uniform", "time"))..., read=Set{Symbol}(first.(read)))
end
