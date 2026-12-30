"""
Models, algorithms and monitors written as their maths. In a function marked [`@maths`](@ref), `grad`, `div`, `flux`, ... are values of the
present fields wherever they stand, `=` names a formula and `.=` stores into a field.
"""
module Maths

using Adapt, StaticArrays, LinearAlgebra
using ScopedValues: ScopedValue, with
using XCALibre.Multithread, XCALibre.Mesh, XCALibre.Fields, XCALibre.ModelFramework, XCALibre.TimeIntegration
using XCALibre.Discretise, XCALibre.Solve, XCALibre.Simulate, XCALibre.Calculate, XCALibre.Equations
using KernelAbstractions
using XCALibre.Multithread: KernelView, foreach_cell, foreach_face, launch!
using XCALibre.Fields: arrays, Track, track, maker, wrote!, uniform, ghosts_current, value_type, in_precision, FieldName, _formula
using XCALibre.ModelFramework: find_term, FieldSpec, Stored, AnyTerm, AnySource, Operator, Model, TermSum, params, NamedValue, Bound, signatures, component_type
using Accessors: @set
using XCALibre.Discretise: source_field, orientation, connects, cell_values!, fixes_value, prepares
using XCALibre.Simulate: mesh, Region, Passes, field_units, make_once
using XCALibre.Calculate: TogetherScheme, Grad, FaceView, NormalGradient, FaceJump, AbstractJump, Reconstruction, ByCondition, FromSolved, value_like, by_condition,
    reconstruct!, OrientedFace, CellPair, corrected, unconnected, face_work, in_one_loop, pooled, Centre, Prefilled, CellsOnly, PatchLaws, NeighbourCells, beyond, conductance, is_paired, pair_side
using XCALibre.Equations: Equation, Elimination, Bindings, rate, ddt!, _nzval, _A
import XCALibre.Calculate: current!, stamp!, read_ghosts!, normal_gradient, flux!, interpolate!, grad!, div!, reconstruct
import XCALibre.Calculate: surface_integral, surface_average, volume_integral, volume_average, jump, boundary_jump, refresh!
import XCALibre.Discretise: face_value, traction
using XCALibre.Equations: System, FieldSplit
import XCALibre.Equations: newton!, grad, solve!, advance!, relax!, eliminate!, integrate!, quantity_of, bind!
using XCALibre.Simulate: domain
import XCALibre.Simulate: old
using XCALibre.TimeIntegration: keeps_rate
using XCALibre.Equations: AssembledSystem, assemble!, product!, keep_stats!, rhs, add_old_flux!, Own, solved_arrays
using XCALibre.Solve: FlexibleGCR, flexible_solve!, anchor!, owned
using XCALibre.Mesh: refuse_derivatives, n_owned_cells, owner_cells

import XCALibre.Fields: feature_rows, FeatureBuffer

import Statistics: mean

export traction, made_by!, pointwise, stored, once, normal_gradient, convected, upwind, mean, flux, reconstruct, driving_force, distance_to_walls, ddt, integrate!, split_pressure, given_sources, solve_with_pressure!, at_faces, quantity, at_nodes, diffusive_flux, feature_matrix, bound_to

include("Maths_1_current.jl")
include("Maths_2_formulas.jl")
include("Maths_3_faces.jl")
include("Maths_4_operators.jl")
include("Maths_5_equations.jl")
include("Maths_5_saddle_point.jl")
include("Maths_5_systems.jl")
include("Maths_6_loops.jl")
include("Maths_7_names.jl")
include("Maths_8_macro.jl")
include("Maths_9_quantities.jl")
include("Maths_10_features.jl")
end
