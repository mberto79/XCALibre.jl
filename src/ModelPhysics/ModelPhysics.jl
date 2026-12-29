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
using XCALibre.ModelFramework: Declared, InSI, to_si, Removed08
import XCALibre.ModelFramework: units, fields, dependencies, lagged, ports, set!, checkpoint_state, restore_state!, update!, derived!, linearise!, solved!, advanced!, start!,
    slot, residuals, constants, source, sources, source_field
using XCALibre.Discretise
using XCALibre.Solve
using XCALibre.Calculate
using XCALibre.Equations
using XCALibre.Equations: rate, ddt!, bind_term, quantity_of
using XCALibre.Maths
import XCALibre.Maths: geometry, _diffusivity
using XCALibre.Maths: schemes_of
using XCALibre.Simulate: old, mesh, declared_view
using XCALibre.Discretise: at_foot, at_face, at, BoundPatch, patch_face_values!, PatchView, CellPair, face_states, patch_value, scaled, mean_value, traction, boundary_flux
import XCALibre.Discretise: foot_gradient, specialise, fixes_value, boundary_law, cell_source, cell_constraint, cell_value, convert_value, state_flux, state_jacobian, conditions, explicit_flux, parts_of
using XCALibre.TimeIntegration
using XCALibre.TimeIntegration: Increment
using XCALibre.Discretise: RobinValue, CrossDiffusion, bounded, inlet_outlet
using XCALibre.Simulate: allgather, values_on_patch, AbstractInterfaceLaw, InterfaceCondition, Side, PortSide
using XCALibre.Simulate: lookup, field_units
import XCALibre.Simulate: mass_flux, coupled_fields, sends, sent, coupled_flux, implicit_exchange, flux_name, flux_scale, bind_side, face_source, maps, needs, starts_from, port_flux, acts_as_wall, receivers, acting
using XCALibre.Calculate: zero_patch_cells!, face_work
import XCALibre.Calculate: grad!
using XCALibre.Simulate

include("0_type_definition.jl")
include("1_kinematics.jl")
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