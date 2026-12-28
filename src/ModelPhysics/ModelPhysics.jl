module ModelPhysics

using Atomix
using KernelAbstractions
using Accessors
using StaticArrays
using Adapt

using LinearAlgebra
using SparseMatricesCSR

using XCALibre.Multithread
using XCALibre.Mesh
using XCALibre.Mesh: on_surface
using XCALibre.Fields
using XCALibre.Fields: in_precision
using XCALibre.ModelFramework
using XCALibre.ModelFramework: find_term, Declared, InSI, to_si, Removed08
import XCALibre.ModelFramework: units, fields, dependencies, setup, ports, set!, checkpoint_state, restore_state!, update!, derived!, linearise!, solved!, advanced!, start!, slot, begin_step!, residuals, constants, source, sources, source_field
using XCALibre.Discretise
using XCALibre.Solve
using XCALibre.Solve: _index_type
using XCALibre.Calculate
using XCALibre.Equations
using XCALibre.Equations: rate, ddt!, bind_term
using XCALibre.Simulate: old, mesh, declared_view
import XCALibre.Equations: bound!
using XCALibre.Discretise: at_face, BoundPatch, patch_face_values!, PatchView, CellPair, face_states, patch_value, scaled, mean_value, traction, boundary_flux, patch_data
import XCALibre.Discretise: specialise, fixes_value, boundary_law, law_reads_data, cell_source, cell_constraint, cell_value, convert_value, state_flux, state_jacobian, conditions, explicit_flux
using XCALibre.TimeIntegration
using XCALibre.TimeIntegration: Increment
using XCALibre.Discretise: RobinValue, CrossDiffusion, bounded, inlet_outlet, unconnected, OrientedFace, face_flux, boundary_stress, own_cell, other_cell
using XCALibre.Simulate: allgather, values_on_patch, AbstractInterfaceLaw, InterfaceCondition, Side, PortSide
import XCALibre.Simulate: coupled_fields, boundary_laws, sends, sent, coupled_flux, implicit_exchange, flux_name, flux_scale, bind_side, face_source, maps, needs, starts_from, port_flux, acts_as_wall, receivers
using XCALibre.Calculate: interior_face_values!, zero_patch_cells!, with_condition
import XCALibre.Calculate: grad!
using XCALibre.Simulate

include("0_type_definition.jl")
include("1_kinematics.jl")
include("2_cell_viscosity.jl")
include("2_flows.jl")
include("2_thermophysical_models.jl")
include("2_laws.jl")

include("2_materials.jl")
include("3_gas_fluxes.jl")

include("Energy/Energy.jl")
include("3_phase_change.jl")

include("Turbulence/Turbulence.jl")
include("4_inlets.jl")
include("4_flow_port.jl")
include("4_film.jl")

include("FluidProperties/FluidProperties.jl")



end # end module