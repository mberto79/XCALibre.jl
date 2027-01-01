module Solvers

using Accessors
using SparseArrays
using StaticArrays
using Statistics
using Krylov
using LinearOperators
using ProgressMeter
using KernelAbstractions
import AcceleratedKernels as AK
using Atomix
using Adapt

using LinearAlgebra
using SparseMatricesCSR

using XCALibre.Multithread
using XCALibre.Simulate: moving_frame, Clock, on_geometry!, cell_view!, old, restart_data!, share!, lookup, region_mesh
using XCALibre.Mesh
using XCALibre.Mesh: refuse_derivatives
using XCALibre.Fields
using XCALibre.Fields: arrays
using XCALibre.ModelFramework
using XCALibre.ModelFramework: find_term, History, restore_history!, landed, Declared, max_dt, step_limits, params
import XCALibre.ModelFramework: derived!, advanced!
import XCALibre.ModelFramework: contract, units
using XCALibre.Discretise
using XCALibre.Discretise: depends, reads, bind_patches, OrientedFace, joins_cells, CellPair, limiter_value, ddt_scheme,
    ddt_weights, OldSum, BoundaryFace, boundary_flux, unconnected, Increment, PredictedScheme
using XCALibre.Solve
using XCALibre.Solve: _index_type, FlexibleGCR, flexible_solve!, anchor!
using XCALibre.Calculate
using XCALibre.Calculate: face_work, face_term!, zero_boundary_faces!, on_patch, map_patches!, two_point_gradient,
    convected_value
using XCALibre.Equations
using XCALibre.Equations: cell_nueff, cell_mueff, CellViscosity, rate, ddt!, integrate!, field_sources, coefficients!, AssembledSystem, product!, keep_stats!, FluxMemory, flux_correction
using XCALibre.ModelPhysics
using XCALibre.ModelPhysics: kinematic_viscosity, dynamic_viscosity, positive, sound_speed, gas_density, total_energy, primitive
using XCALibre.IOFormats
using XCALibre.Postprocess
using XCALibre.ReferenceFrames

import XCALibre.ModelPhysics as ModelPhysics
using XCALibre.Driver
import XCALibre.Driver: run!, setup, start!, iterate!, predicted, constraints, built_on, accepts, writes, residuals, slots,
    update_models!, default_algorithm, max_outer_loops, step_dt, sets_time, supports,
    output_fields, restart_flux, checkpoint_state, restore_state!
using XCALibre.Driver: first_pass, last_pass
import XCALibre.Driver: courant_criteria, time_step_limits, explicit, courant_rate!, face_flux, cell_weight, target_courant,
    max_time_step
using XCALibre.Driver: CourantCriterion, FluxCourant, TimeStepLimit, TimeStepControl, ConvectiveCo, update_time_step!,
    landed_step, cell_time_step, terms_dt, courant_numbers

include("Solvers_0_functions.jl")
include("Solvers_0_viscous_stress.jl")
include("Solvers_1_SIMPLE.jl")
include("Solvers_1_Coupled.jl")
include("Solvers_1_LAPLACE.jl")
include("Solvers_1_CSIMPLE.jl")
include("Solvers_2_PISO.jl")
include("Solvers_2_CPISO.jl")
include("Solvers_4_Godunov.jl")
include("Solvers_5_Multiphase.jl")
include("Solvers_6_potential_flow.jl")
include("Solvers_1_FilmModel.jl")

# the reference pressure of the pressure-based algorithms, in the units of the pressure each solves
units(::Type{<:Union{SIMPLE,SIMPLEC,Coupled,PISO,CSIMPLE,CSIMPLEC,CPISO}}) = (pref=SI.of(:p),)
units(::Type{<:VOFPISO}) = (pref=SI.of(:p_rgh),)

end
