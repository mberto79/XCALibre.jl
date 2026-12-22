export VTKWriter3D
export VTKWriter2D


# NEW SECTION: collection of the written steps with their times (ParaView animates in physical time)

# `file` lists XML files as a `.pvd` collection, legacy `.vtk` files as a `.vtk.series` (a `.pvd` takes XML
# files only), several regions as one `.vtm` a step; `root` writes it (rank 0)
struct Collection
    file::String
    extension::String
    root::Bool
    entries::Vector{Pair{Float64,String}}
end

# the steps an earlier run listed in this directory are kept until a write passes them (a restart, a continued run)
function Collection(extension::String; root::Bool=true)
    file = abspath(extension == ".vtk" ? "results.vtk.series" : "results.pvd")
    Collection(file, extension, root, isfile(file) ? _read_collection(file) : Pair{Float64,String}[])
end

_read_collection(file) = [parse(Float64, m[1]) => String(m[2]) for m ∈ eachmatch(endswith(file, ".pvd") ?
    r"timestep=\"([^\"]+)\"[^>]*file=\"([^\"]+)\"" : r"\"time\": ([^,}\s]+), \"name\": \"([^\"]+)\"", read(file, String))]

# steady files by iteration, transient ones by time, rounded in its own precision so summed steps print as the
# time they land on
# time is nothing in a steady run: its files are named by iteration
_vtk_name(iteration, ::Nothing) = @sprintf "iteration_%i" iteration
_vtk_name(iteration, time) = "time_" * string(_time_digits(time))
_time_digits(t::AbstractFloat) = round(t; sigdigits=floor(Int, precision(t)*log10(2)) - 2)

# lists the files of `iteration` at `time` in the writer's collection (results.pvd or results.vtk.series), dropping
# entries of an earlier run at or after `time`; writers without a collection do nothing
add_to_collection!(writer, iteration, time) = nothing

function add_to_collection!(c::Collection, iteration, time)
    c.root || return nothing
    t = Float64(something(time, iteration))
    filter!(e -> first(e) < t - 1e-9*max(abs(t), 1.0), c.entries)
    push!(c.entries, t => _vtk_name(iteration, time)*c.extension)
    tmp = c.file*".tmp"
    open(io -> _write_collection(io, c), tmp, "w")
    mv(tmp, c.file; force=true)
    nothing
end

function _write_collection(io, c::Collection)
    if c.extension == ".vtk"
        println(io, "{\n  \"file-series-version\": \"1.0\",\n  \"files\": [")
        println(io, join(("    {\"time\": $(t), \"name\": \"$(f)\"}" for (t, f) ∈ c.entries), ",\n"))
        println(io, "  ]\n}")
    else
        println(io, "<?xml version=\"1.0\"?>\n<VTKFile type=\"Collection\" version=\"0.1\">\n <Collection>")
        foreach(((t, f),) -> println(io, "  <DataSet timestep=\"$(t)\" part=\"0\" file=\"$(f)\"/>"), c.entries)
        println(io, " </Collection>\n</VTKFile>")
    end
end

# NEW SECTION: writers

struct VTKWriter3D{H,F}
    header::H
    footer::F
    collection::Collection
end

struct VTKWriter2D{H,F}
    header::H
    footer::F
    collection::Collection
end

# one binary piece: the mesh arrays (points, then cells) and the cell group of each cell, as appended blocks, made once;
# `ncells` owned cells; `parts` pieces of a distributed run (0 serial), `rank` this piece; `region`, the folder of its
# files with several regions
const VTKArray = @NamedTuple{name::String, type::String, components::Int, bytes::Vector{UInt8}}
struct VTKBinaryWriter
    npoints::Int
    ncells::Int
    mesh_arrays::Vector{VTKArray}
    cell_arrays::Vector{VTKArray}
    rank::Int
    parts::Int
    collection::Collection
    region::String
end

add_to_collection!(w::Union{VTKWriter2D,VTKWriter3D,VTKBinaryWriter}, iteration, time) =
    add_to_collection!(w.collection, iteration, time)

# the writers of the regions of a run: one entry a step, of several regions the multiblock file that opens them together
function add_to_collection!(writers::AbstractVector, iteration, time)
    length(writers) == 1 || write_multiblock(writers, iteration, time)
    add_to_collection!(first(writers), iteration, time)
end
write_multiblock(writers, iteration, time) = nothing
function write_multiblock(writers::AbstractVector{VTKBinaryWriter}, iteration, time)
    c = first(writers).collection
    c.root || return nothing
    name = _vtk_name(iteration, time)
    open(joinpath(dirname(c.file), name*c.extension), "w") do io
        println(io, "<?xml version=\"1.0\"?>\n<VTKFile type=\"vtkMultiBlockDataSet\" version=\"1.0\">\n <vtkMultiBlockDataSet>")
        foreach(((i, w),) -> println(io, "  <DataSet index=\"$(i - 1)\" name=\"$(w.region)\" file=\"$(w.region)/$name$(_extension(w))\"/>"),
            enumerate(writers))
        println(io, " </vtkMultiBlockDataSet>\n</VTKFile>")
    end
    nothing
end
_extension(w::VTKBinaryWriter) = w.parts > 0 ? ".pvtu" : ".vtu"
