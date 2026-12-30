module Distribute

using SparseArrays, StaticArrays, Accessors, LinearAlgebra
using MPI, Metis
using Printf
using Logging
using KernelAbstractions, Atomix
import Adapt
using XCALibre.Mesh
using XCALibre.Mesh: joined, turns, cells_of_nodes, _renumbered, name_interior_faces!, _embedded, _in_plane
using XCALibre.FoamMesh
import XCALibre.FoamMesh: read_neighbour, polymesh, read_facezones
import XCALibre.Mesh: weight_delta_e
using XCALibre.Fields
import XCALibre.Fields as Fields
using XCALibre.Fields: parts, arrays, read_ghosts!
using XCALibre.Multithread
using XCALibre.ModelFramework
using XCALibre.ModelFramework: Columns
using XCALibre.Discretise
using XCALibre.Solve
using XCALibre.ModelPhysics
using XCALibre.Calculate
using XCALibre.Calculate: connected_nodes, NodeTurns
using XCALibre.Equations
import XCALibre.Equations as Equations
using XCALibre.Solvers
import XCALibre.Driver as Driver
import XCALibre.Simulate
using XCALibre.Simulate: is_root
import XCALibre.Fields: initialise!
import XCALibre.Solvers
import XCALibre.Calculate
import XCALibre.Mesh: bounding_box, patch_geometry, facing_faces, no_facing_face
import XCALibre.Mesh: _host_mesh, _mesh_quality, _mesh_report
import XCALibre.ModelFramework: _A, _b, _rowptr, _colval, _nzval, get_phi, get_values, checkpoint_state, restore_state!
import XCALibre.Solve
import XCALibre.Solve: solve_system!, residual, setReference!
using XCALibre.IOFormats
import XCALibre.IOFormats: initialise_writer, VTKBinaryWriter, _sync_polyMesh_order
import XCALibre.Mesh: _get_backend
import XCALibre.Multithread: kernel_backend

include("Distribute_0_types.jl")
include("Distribute_1_partition.jl")
include("Distribute_2_halo.jl")
include("Distribute_3_fields.jl")
include("Distribute_4_linalg.jl")
include("Distribute_5_solvers.jl")
include("Distribute_5_mixed_precision.jl")
include("Distribute_6_format.jl")
include("Distribute_7_io.jl")
include("Distribute_8_foam.jl")
include("Distribute_9_repartition.jl")
include("Distribute_10_interfaces.jl")

__init__() = (Solve._LOG_RANK[] = is_root)

end # module
