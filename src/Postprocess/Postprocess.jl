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
using XCALibre.Fields: parts, arrays
using XCALibre.Calculate
using XCALibre.Discretise
using XCALibre.Discretise: boundary_stress, patch_face_values!, unconnected
using XCALibre.Equations: bind!, grad
using XCALibre.ModelPhysics
using XCALibre.ModelPhysics: momentum_density, conserved_flux, AbstractMultiphase
using XCALibre.Solve
using XCALibre.Simulate
using XCALibre.TimeIntegration
using XCALibre.Simulate: restart_data!, restart_field, mesh, patch_values, patch_sum, lookup, allreduce_sum, _weights
import XCALibre.Simulate: surface_integral
using XCALibre.Driver
using XCALibre.Driver: of_region, has_field, has_patch
using XCALibre.ModelFramework: Bound, NamedValue, set!, FieldSpec, Like, SI, params, to_si, with_units, InSI, Removed08
import XCALibre.ModelFramework: units
import XCALibre.Driver: watches, monitor_name, setup, fields, update!, row, table, row_units, outputs, accumulates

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
