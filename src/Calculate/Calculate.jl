module Calculate

using StaticArrays
using SparseArrays
using Accessors
using Adapt
using Atomix
using KernelAbstractions
import KernelAbstractions as KA
import AcceleratedKernels as AK
using GPUArrays

using LinearAlgebra
using SparseMatricesCSR

using XCALibre.Multithread
using XCALibre.Mesh
using XCALibre.Mesh: orthogonal_coefficient, local_index, turns, to_partner, turns_to_root, joined, boundary_index, rotate
using XCALibre.Fields
using XCALibre.Fields: field_kind, uniform, wrote!, maker, ghosts_current
import XCALibre.Fields: value_type, its_values, read_ghosts!
using XCALibre.Fields: arrays, parts
using XCALibre.ModelFramework
using XCALibre.TimeIntegration
using XCALibre.ModelFramework: Removed08
using XCALibre.Discretise
using XCALibre.Discretise: face_weights, face_correction, ConnectionFace, CellPair, OrientedFace, BoundaryFace, bind_patches,
    face_flux, boundary_stress, _assembled_sum, boundary_flux, unconnected, is_paired, pair_side, scaled, conductance, to_side, from_across, connects,
    own_cell, other_cell, _own_face, joins_cells, reconstruct, patch_face_values!, patch_faces, patch_data, respond, share, at_foot, NeighbourCells, along, lsq_weight, lsq_square, lsq_term, lsq_solve, lsq_inverse
import XCALibre.Discretise: specialise
using XCALibre.Solve
using XCALibre.Solve: _index_type
using XCALibre.Simulate
using XCALibre.Simulate: region_mesh, region_clock, region_boundaries, registered_name, frame_flux, pooled, _weights
import XCALibre.Simulate: mesh


include("Calculate_0_around.jl")
include("Calculate_0_gradient.jl")
include("Calculate_0_gradient_cell_limiter.jl")
include("Calculate_0_gradient_venkat_limiter.jl")
include("Calculate_0_gradient_face_limiter.jl")
include("Calculate_0_gradient_mface_limiter.jl")
include("Calculate_0_divergence.jl")
include("Calculate_1_green_gauss.jl")
include("Calculate_1_face_jumps.jl")
include("Calculate_1_least_squares.jl")
include("Calculate_2_interpolation.jl")
include("Calculate_3_term_fluxes.jl")
include("Calculate_4_wall_distance.jl")
include("Calculate_4_cell_length.jl")
include("Calculate_5_surface_sums.jl")
include("Calculate_6_integrals.jl")
include("Calculate_7_connections.jl")
include("Calculate_8_nodes.jl")
include("Calculate_9_interface.jl")
include("Calculate_10_together.jl")

end