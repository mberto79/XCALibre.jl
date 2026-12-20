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

# ("name", field) pairs of the cells and of the nodes, in their order: cell data and point data
function by_location(args)
    for (label, field) ∈ args
        _location(field) isa MeshLocation || throw(ArgumentError("$label: cell or node values are written, got $(typeof(field))"))
    end
    Tuple(a for a ∈ args if _location(a[2]) isa AtCell), Tuple(a for a ∈ args if _location(a[2]) isa AtNode)
end
# the SI dimensions of a written field `(name, field, units)`; `nothing` when not given
_written_units(a::Tuple) = length(a) > 2 ? a[3] : nothing
_location(f::AbstractField) = location(f)
_location(f) = nothing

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