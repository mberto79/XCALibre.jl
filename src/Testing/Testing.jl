"""
    XCALibre.Testing

Conformance tests for extension points: in-memory meshes ([`test_mesh_2d`](@ref),
[`test_mesh_3d`](@ref)), [`test_scheme`](@ref) and [`check_conventions`](@ref). Loaded with
XCALibre but not exported by it: call `using XCALibre.Testing`.
"""
module Testing

using Test
using LinearAlgebra
using StaticArrays
using KernelAbstractions
using XCALibre.Mesh
using XCALibre.UNV2
using XCALibre.UNV3
using XCALibre.Fields
using XCALibre.ModelFramework
using XCALibre.Discretise
using XCALibre.Discretise: OrientedFace, CellPair
using XCALibre.Solve
using XCALibre.Simulate

export test_mesh_2d, test_mesh_3d, test_scheme, check_conventions, CONVENTION_RULES

include("Testing_1_meshes.jl")
include("Testing_2_schemes.jl")
include("Testing_3_conventions.jl")

end
