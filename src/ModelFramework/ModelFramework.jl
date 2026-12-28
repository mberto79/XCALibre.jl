module ModelFramework

using Accessors
using Accessors: ConstructionBase
using ScopedValues: ScopedValue, with
using SparseArrays
using StaticArrays
using Adapt
using LinearOperators

using LinearAlgebra
using SparseMatricesCSR

using Krylov
import KrylovPreconditioners as KP
using KernelAbstractions
using Serialization: serialize, deserialize

using XCALibre.Multithread
using XCALibre.Multithread: first_touch, _active_backend, zeros_like, Stash
import XCALibre.Multithread: nonvalue
using XCALibre.Mesh
using XCALibre.Mesh: _check_index_capacity, _get_backend, patch_ids, turns
using XCALibre.Fields
using XCALibre.Fields: uniform

include("ModelFramework_0_types.jl")
include("ModelFramework_1_operations.jl")
include("ModelFramework_2_access_functions.jl")
include("ModelFramework_3_checkpoint.jl")
include("ModelFramework_4_models.jl")
include("ModelFramework_5_components.jl")
include("ModelFramework_6_maths.jl")

end