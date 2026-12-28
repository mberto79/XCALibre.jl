module Solvers

using Accessors
using SparseArrays
using StaticArrays
using Statistics
using Krylov
using LinearOperators
using ProgressMeter
using KernelAbstractions
using Atomix
using Adapt

using LinearAlgebra
using SparseMatricesCSR

using XCALibre.Multithread
using XCALibre.Simulate: moving_frame, on_geometry!, cell_view!, old, restart_data!, share!, lookup, region_mesh
using XCALibre.Mesh
using XCALibre.Mesh: refuse_derivatives, keeps
using XCALibre.Fields
using XCALibre.Fields: arrays
using XCALibre.ModelFramework
using XCALibre.ModelFramework: find_term, History, restore_history!, Declared, max_dt, step_limits, params, SI, InSI
using XCALibre.ModelPhysics: default_flux_memory
import XCALibre.ModelFramework: derived!, advanced!, linearise!
import XCALibre.ModelFramework: contract, units
using XCALibre.Discretise
using XCALibre.Discretise: depends, reads, bind_patches, OrientedFace, joins_cells, CellPair, limiter_value, ddt_scheme,
    BoundaryFace, boundary_flux, unconnected
using XCALibre.TimeIntegration
using XCALibre.TimeIntegration: ddt_weights, OldSum, Increment, PredictedScheme, time_accurate
using XCALibre.Solve
using XCALibre.Solve: _index_type, FlexibleGCR, flexible_solve!, anchor!
using XCALibre.Calculate
using XCALibre.Calculate: jump_of, face_work, face_term!, zero_boundary_faces!, with_condition, map_patches!
using XCALibre.Equations
using XCALibre.ModelPhysics: cell_nueff, cell_mueff, eddy_diffusivity, eddy_diffusivity!
using XCALibre.Equations: rate, ddt!, integrate!, field_sources, coefficients!, AssembledSystem, product!, keep_stats!, FluxMemory
using XCALibre.ModelPhysics
using XCALibre.ModelPhysics: kinematic_viscosity, dynamic_viscosity, sound_speed, density, PerfectGas, gas_state, primitive, weight_power, material, wall_friction, wall_share, momentum_factor
using XCALibre.IOFormats
using XCALibre.Postprocess
using XCALibre.ReferenceFrames

import XCALibre.ModelPhysics as ModelPhysics
using XCALibre.Driver
import XCALibre.Driver: run!, setup, start!, iterate!, built_on, accepts, writes, residuals, slots, closes_pass,
    update_models!, default_algorithm, max_outer_loops, step_dt, supports,
    output_fields, restart_flux
using XCALibre.Driver: first_pass, last_pass
import XCALibre.Driver: courant_criteria, time_step_limits, pseudo_time, courant_rate!, face_flux, cell_weight, target_courant,
    max_time_step
using XCALibre.Driver: CourantCriterion, FluxCourant, TimeStepLimit, TimeStepControl, ConvectiveCo, update_time_step!,
    cell_time_step, courant_numbers

include("Solvers_0_functions.jl")
include("Solvers_0_viscous_stress.jl")
include("Solvers_0_buoyancy.jl")
include("Solvers_1_SIMPLE.jl")
include("Solvers_1_Coupled.jl")
include("Solvers_1_HeatConduction.jl")
include("Solvers_1_CSIMPLE.jl")
include("Solvers_2_PISO.jl")
include("Solvers_0_incompressible.jl")
include("Solvers_2_CPISO.jl")
include("Solvers_4_Godunov.jl")
include("Solvers_5_VOFPISO.jl")
include("Solvers_5_DriftFluxPISO.jl")
include("Solvers_5_two_phase.jl")
include("Solvers_6_potential_flow.jl")
include("Solvers_2_Film.jl")

# the reference pressure of the pressure-based algorithms, in the units of the pressure each solves
units(::Type{<:Union{SIMPLE,SIMPLEC,Coupled,PISO}}) = (pref=SI.of(:p),)
units(::Type{<:CompressibleFamily}) = (pref=SI.of(:p), p_limits=SI.of(:p))
units(::Type{<:TwoPhasePISO}) = (pref=SI.of(:p_rgh),)

end
