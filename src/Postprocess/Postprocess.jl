module Postprocess

using StaticArrays

using LinearAlgebra
using SparseMatricesCSR
using GPUArrays
using KernelAbstractions

using Adapt
using XCALibre.Multithread
using XCALibre.Mesh
using XCALibre.Fields
using XCALibre.Calculate
using XCALibre.Discretise
import XCALibre.Calculate: value_like, value_in, on_faces
using XCALibre.Equations: Equations, grad
using XCALibre.ModelPhysics
using XCALibre.ModelFramework: ViscousStress
using XCALibre.ModelPhysics: momentum_density, mass_flux_units
using XCALibre.Solve
using XCALibre.Simulate
using XCALibre.TimeIntegration
using XCALibre.Simulate: mesh, patch_values, region_boundaries, face_source
using XCALibre.Driver
using XCALibre.Driver: of_region, has_field, has_patch, check_cells
using XCALibre.ModelFramework: Bound, NamedValue, set!, FieldSpec, Like, SI, params, to_si, with_units, InSI, Removed08
import XCALibre.ModelFramework: units
import XCALibre.Driver: watches, monitor_name, fields, update!, measure, measure_units, table, roles, own_state, outputs, accumulates
import XCALibre.Maths
using XCALibre.Maths

include("Postprocess_functions.jl")
include("Postprocess_0_field_average.jl")
include("Postprocess_1_field_rms.jl")
include("Postprocess_2_reynolds_stress_tensor.jl")
include("Postprocess_3_Q-criterion.jl")
include("Postprocess_4_probe.jl")
include("Postprocess_5_forces.jl")
include("Postprocess_6_monitors.jl")
include("Postprocess_7_cylindrical.jl")
include("Postprocess_8_sample.jl")
end
