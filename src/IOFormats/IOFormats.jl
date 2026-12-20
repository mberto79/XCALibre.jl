module IOFormats

using XCALibre.Mesh
import XCALibre.FoamMesh
using XCALibre.Fields
using XCALibre.Fields: location
using XCALibre.Discretise
using XCALibre.Discretise: BoundPatch
using KernelAbstractions
using Adapt
using LinearAlgebra
using StaticArrays
using Printf

# ("name", field) pairs of the cells, of the nodes and of patches, in their order: cell data, point data, patch values
function by_location(args)
    for (label, field) ∈ args
        location(field) isa MeshLocation || throw(ArgumentError("$label: cell, node or patch values are written, got $(typeof(field))"))
    end
    on(L) = Tuple(a for a ∈ args if location(a[2]) isa L)
    on(AtCell), on(AtNode), on(AtPatch)
end
# the SI dimensions of a written field `(name, field, units)`; `nothing` when not given
_written_units(a::Tuple) = length(a) > 2 ? a[3] : nothing

# the fields a writer takes: values of the cells or the nodes
const WrittenScalar = Union{ScalarField,NodeScalarField}
const WrittenVector = Union{VectorField,NodeVectorField}

include("VTK/VTK_types.jl")
include("VTK/VTK_writer.jl")
include("VTK/VTK_writer_3D.jl")
include("VTK/VTK_binary.jl")

include("OpenFOAM/OpenFOAM_types.jl")
include("OpenFOAM/OpenFOAM_writer.jl")
include("OpenFOAM/OpenFOAM_binary.jl")
include("OpenFOAM/OpenFOAM_reader.jl")

include("JSON/JSON_writer.jl")

include("0_save_postprocessing.jl")

end