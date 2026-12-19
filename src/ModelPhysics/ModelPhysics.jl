module ModelPhysics

using Atomix
using KernelAbstractions
using Accessors
using StaticArrays
using Adapt
import AcceleratedKernels as AK

using LinearAlgebra
using SparseMatricesCSR

using XCALibre.Multithread
using XCALibre.Mesh
using XCALibre.Fields
using XCALibre.ModelFramework
using XCALibre.ModelFramework: find_term, Declared, InSI, to_si
import XCALibre.ModelFramework: units, fields, dependencies, setup, update!, derived!, slot, begin_step!, residuals, constants
using XCALibre.Discretise
using XCALibre.Solve
using XCALibre.Solve: _index_type
using XCALibre.Calculate
using XCALibre.Equations
using XCALibre.Equations: rate, ddt!
using XCALibre.Simulate: old, mesh
import XCALibre.Equations: bound!
using XCALibre.Discretise: CellPair, is_connection
using XCALibre.Calculate: interior_face_values!, zero_patch_cells!, viscous_work!
import XCALibre.Calculate: grad!
using XCALibre.Simulate

include("0_type_definition.jl")
include("1_kinematics.jl")
include("2_flows.jl")
include("2_legacy_parts.jl")
include("2_thermophysical_models.jl")

include("Energy/Energy.jl")

include("2_materials.jl")

include("Turbulence/Turbulence.jl")
legacy_part(x::Union{RANS,LES,Energy}) = x.args # 0.7 wrappers, removed in 0.8.0

include("FluidProperties/FluidProperties.jl")



end # end module