module IOFormats

using XCALibre.Mesh
import XCALibre.FoamMesh
using XCALibre.Fields
using XCALibre.Discretise
using KernelAbstractions
using Adapt
using LinearAlgebra
using StaticArrays
using Printf

include("VTK/VTK_types.jl")
include("VTK/VTK_writer.jl")
include("VTK/VTK_writer_3D.jl")
include("VTK/VTK_binary.jl")

include("OpenFOAM/OpenFOAM_types.jl")
include("OpenFOAM/OpenFOAM_writer.jl")
include("OpenFOAM/OpenFOAM_binary.jl")

include("JSON/JSON_writer.jl")

include("0_save_postprocessing.jl")

end