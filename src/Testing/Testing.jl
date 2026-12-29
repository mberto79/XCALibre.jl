"""
    XCALibre.Testing

Conformance tests for extension points: in-memory meshes ([`test_mesh_2d`](@ref),
[`test_mesh_3d`](@ref)), [`test_scheme`](@ref), [`test_bc`](@ref), [`test_algorithm`](@ref) with its small cases, [`test_monitor`](@ref), [`test_material`](@ref), [`test_model`](@ref), [`test_interface`](@ref), [`test_component`](@ref) and
[`check_conventions`](@ref). Loaded with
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
using XCALibre.TimeIntegration
using XCALibre.Discretise
using XCALibre.Discretise: OrientedFace, CellPair, BoundaryFace, has_cell_source, has_cell_constraint, has_cell_value
using XCALibre.ModelFramework: _A, _nzval, _rowptr, _colval
using XCALibre.Multithread: unstash!
using XCALibre.Solve
using XCALibre.Calculate
using XCALibre.Equations
using XCALibre.Simulate
using XCALibre.Simulate: mesh
using XCALibre.ModelPhysics
using XCALibre.Driver
using XCALibre.Maths
using XCALibre.Distribute
import XCALibre.Driver as Driver
import XCALibre.ModelFramework as ModelFramework
import XCALibre.ModelPhysics as ModelPhysics
import XCALibre.Distribute as Distribute
using Adapt: adapt
using Accessors: @set

export test_mesh_2d, test_mesh_3d, test_scheme, check_conventions, CONVENTION_RULES
export test_algorithm, conduction_case, cavity_case, bound, test_monitor, test_bc, test_material, test_model, model_case, test_source
export test_interface, slab_regions, test_component
export TestBackend, backend_mesh, gather_cells, is_distributed, shared_dir

include("Testing_1_meshes.jl")
include("Testing_2_schemes.jl")
include("Testing_3_conventions.jl")
include("Testing_4_algorithms.jl")
include("Testing_5_backends.jl")
include("Testing_6_monitors.jl")
include("Testing_7_bcs.jl")
include("Testing_8_materials.jl")
include("Testing_9_models.jl")
include("Testing_10_sources.jl")
include("Testing_11_interfaces.jl")
include("Testing_12_components.jl")

end
