module Equations

using Accessors
using Adapt
using KernelAbstractions
using LinearAlgebra
using Printf
using StaticArrays

using XCALibre.Multithread
using XCALibre.Mesh
using XCALibre.Fields
using XCALibre.ModelFramework
using XCALibre.ModelFramework: Unbound, _terms, _sources, _model_kind
using XCALibre.Discretise
using XCALibre.Solve
import XCALibre.Solve: relax!
import XCALibre.ModelFramework: find_term, checkpoint_state, restore_state!
import XCALibre.Multithread: nonvalue
import XCALibre.Calculate: div_tensor_periodic!
using XCALibre.Calculate: boundary_gradient
import XCALibre.Calculate as Calculate
using XCALibre.Calculate: wall_distance_config, normal_distance!
using XCALibre.Simulate
using XCALibre.Simulate: region_mesh, region_clock, declared_view, register!, first_pass, old, on_step_start!,
    restart_data!
using XCALibre.Discretise: connection, previous_levels, ddt_weights, OldSum, cell_sources!, cell_constraints!, check_cell_sources
using XCALibre.Calculate

include("Equations_0_types.jl")
include("Equations_1_bind.jl")
include("Equations_2_solve.jl")
include("Equations_3_viscous_stress.jl")
include("Equations_4_wall_distance.jl")
include("Equations_5_bindings.jl")
include("Equations_6_ddt_correction.jl")
include("Equations_7_rates.jl")

end
