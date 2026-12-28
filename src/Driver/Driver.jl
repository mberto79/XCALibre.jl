module Driver

using Printf
using LinearAlgebra: norm, dot
import ProgressMeter
import ProgressMeter: finish! # one function: scripts that also use ProgressMeter see no clash

using StaticArrays: StaticVector
using XCALibre.Multithread
using XCALibre.Multithread: plain
import XCALibre.Multithread: nonvalue
using XCALibre.Mesh
using XCALibre.Fields
using XCALibre.Fields: parts, arrays, _flat, field_names
using XCALibre.ModelFramework: find_term, unmarked, Every, Time, Divergence, Laplacian, AbstractModifier, SI
import XCALibre.ModelFramework: units, setup, update!, residuals, fields, dependencies, reads, local_names, model_name, max_dt, due, derived!, linearise!, solved!, advanced!, start!, begin_step!, slot, checkpoint_state, restore_state!, write_binary, read_binary, contract, tolerance
using XCALibre.ModelFramework: AbstractComponent, ScalarSpec, PatchFieldSpec, NamedValue, ports, Bound, AbstractModel, FieldSpec, Like, AbstractSlot, BeforeFlow, AfterPhase, AfterCorrection, AfterFlow, Declared,
    allocate, _pairs, set!, Lagged, registry_name, step_limits, BinaryState, History, restore_history!, MissingMethodError
using XCALibre.TimeIntegration
using XCALibre.TimeIntegration: AbstractRunTime, AbstractTimeStepping, MinDt, MeanDt, MaxDt, first_step, outer_loops, end_time, marching, implicit_scheme,
    TimeLevels, StepWindow, PredictedScheme, AlphaScheme, tableau, n_stages, landed, open_step!, prediction_ratio!,
    evaluate_at!, reopen_step!, close_step!, make_sources!, error_sums!, largest_error, extrapolated!, explicit!
import XCALibre.TimeIntegration: end_step!, next_stage!, reject_step!
using XCALibre.Discretise: ddt_scheme, Linear, begin_boundaries_step!, boundary_states, restore_boundary_states!
using XCALibre.Solve
using XCALibre.Calculate: surface_sum!, Grad, grad!, value_like
using XCALibre.Simulate
using XCALibre.Simulate: mesh, domain, old, restart_data!, name_parts!, BINDING, share!, state_fields, declare!, entries, oriented_fields, rank_broadcast, region_boundaries, prepare_boundaries!, lookup, check_sources, registry_names, check_read, own_entry, given, Settings
import XCALibre.Simulate: first_pass, last_pass, is_root
using XCALibre.Simulate: InterfaceSide, Port, FacedPatch, NoCells, bind_interface!, join_sides!, place, send!, send_initial!, took!, flux_balance, flux_name, has_flux, patch_side, imbalance, sides_state, restore_sides!, ImplicitExchange, add_exchange!, has_exchange
using XCALibre.Mesh: Conformal, joined
using XCALibre.Equations
using XCALibre.Equations: step_quantities!, starts_from_solves!, _has_matrix, JointSystem, Quantity
using XCALibre.ModelPhysics: Physics, declare, prescribed, physics_values, conserved_flux
import XCALibre.Maths
using XCALibre.Maths: is_maths, unwrapped, resolved, all_current!, refresh_reads!
import XCALibre.Maths: define!
using XCALibre.ModelFramework: params, to_si
using XCALibre.IOFormats: initialise_writer, write_results, save_postprocessing, add_to_collection!, FoamLayout, write_foam_field,
    read_foam_field, read_foam_fields!, read_foam_parts, read_foam_labels, read_foam_time, polymesh_dir, region_dir, _foam_mesh_matches, write_foam_mesh, write_foam_labels, write_json
import TOML
import DataAPI: describe # one function with DataFrames' describe
using ScopedValues: with
using Accessors: @set
using KernelAbstractions

export run!

include("Driver_0_contract.jl")
include("Driver_1_log.jl")
include("Driver_2_run.jl")
include("Driver_3_report.jl")
include("Driver_4_mesh_change.jl")
include("Driver_5_monitors.jl")
include("Driver_6_snapshot.jl")
include("Driver_7_checkpoint.jl")
include("Driver_8_describe.jl")
include("Driver_9_physics.jl")
include("Driver_10_courant.jl")
include("Driver_11_time_step.jl")
include("Driver_12_step_error.jl")
include("Driver_13_interfaces.jl")
include("Driver_14_components.jl")

end
