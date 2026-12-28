"""
Models, algorithms and monitors written as their maths. In a function marked [`@maths`](@ref), `grad`, `div`, `flux`, ... are values of the
present fields wherever they stand, `=` names a formula and `.=` stores into a field.
"""
module Maths

using Adapt, StaticArrays, LinearAlgebra, Base.ScopedValues
using XCALibre.Multithread, XCALibre.Mesh, XCALibre.Fields, XCALibre.ModelFramework, XCALibre.TimeIntegration
using XCALibre.Discretise, XCALibre.Solve, XCALibre.Simulate, XCALibre.Calculate, XCALibre.Equations
using KernelAbstractions
using XCALibre.Multithread: KernelView, foreach_cell, foreach_face, launch!
using XCALibre.Fields: arrays, Track, track, maker, wrote!, uniform, ghosts_current, value_type, in_precision, FieldName, _formula
using XCALibre.ModelFramework: find_term, FieldSpec, Stored, AnyTerm, AnySource, Operator, Model, TermSum, params, NamedValue, Bound
using Accessors: @set
using XCALibre.Discretise: source_field, orientation, connects, cell_values!, fixes_value, prepares
using XCALibre.Simulate: mesh, Region, Passes, field_units
using XCALibre.Calculate: TogetherScheme, Grad, FaceView, Div, NormalGradient, FaceJump, AbstractJump, Reconstruction, ByCondition, FromSolved, value_like, by_condition,
    reconstruct!, OrientedFace, CellPair, read_ghosts!, corrected, unconnected, face_work, pooled, Centre, Prefilled, CellsOnly, beyond, conductance, is_paired, pair_side
using XCALibre.Equations: Equation, Elimination, OwnConditions, Bindings, rate, ddt!, _nzval, _A
import XCALibre.Calculate: current!, stamp!, normal_gradient, flux!, interpolate!, grad!, div!, reconstruct
import XCALibre.Calculate: surface_integral, surface_average, volume_integral, volume_average, jump, boundary_jump, refresh!
import XCALibre.Discretise: face_value, traction
import XCALibre.Equations: grad, solve!, advance!, relax!, eliminate!, integrate!
using XCALibre.Simulate: domain
import XCALibre.Simulate: old
using XCALibre.Equations: AssembledSystem, assemble!, product!, keep_stats!, rhs, add_old_flux!, eliminate!, Own
using XCALibre.Solve: FlexibleGCR, flexible_solve!, anchor!, owned
using XCALibre.Mesh: refuse_derivatives, n_owned_cells
import XCALibre.ModelFramework: dependencies

import Statistics: mean

export traction, made_by!, pointwise, stored, once, normal_gradient, convected, upwind, mean, flux, reconstruct, driving_force, distance_to_walls, ddt, integrate!, split_pressure, given_sources, solve_with_pressure!, at_faces

include("Maths_1_current.jl")
include("Maths_2_formulas.jl")
include("Maths_3_faces.jl")
include("Maths_4_operators.jl")
include("Maths_5_equations.jl")
include("Maths_5_saddle_point.jl")
include("Maths_6_loops.jl")
include("Maths_7_names.jl")
include("Maths_8_macro.jl")
end
