"""
Prototype: models and algorithms written as their maths. In a function marked `@maths`, `=` stores into a field of the
signature and defines anything else; `grad`, `div`, `flux`, ... are current wherever they are read.
"""
module Maths
export @maths, reads_all, CHECKING, RECORDING, define!
export normal_gradient, carried, upwind, flux, reconstruct, eliminate, balanced, ddt, stored

using Adapt, StaticArrays, LinearAlgebra, Base.ScopedValues
using XCALibre.Multithread, XCALibre.Mesh, XCALibre.Fields, XCALibre.ModelFramework, XCALibre.TimeIntegration
using XCALibre.Discretise, XCALibre.Solve, XCALibre.Simulate, XCALibre.Calculate, XCALibre.Equations, XCALibre.ModelPhysics, XCALibre.Solvers
using XCALibre.Fields: root, track, maker, wrote!, Track, TRACKS, uniform, _formula, _unstored, value_type
using XCALibre.Simulate: mesh, Region
using XCALibre.Calculate: Grad, FaceView, Div, NormalGradient, FaceJump, Reconstruction, value_like, by_condition, reconstruct!, OrientedFace, CellPair
using XCALibre.Equations: Equation, Elimination, H!, _schemes, _face_bcs, OwnConditions, Bindings, rate, ddt!, add_flux!, _nzval, _A
using XCALibre.Discretise: source_field
using XCALibre.ModelFramework: AnyTerm, AnySource, Operator, Model, params
import XCALibre.Calculate: current!, stamp!, flux!, interpolate!, grad!, div!
import XCALibre.Discretise: face_value, normal_gradient
import XCALibre.Equations: grad, solve!, advance!, eliminate!
import XCALibre.Simulate: old
using XCALibre.Driver: update_models!

include("Maths_1_current.jl")
include("Maths_2_operators.jl")
include("Maths_3_equations.jl")
include("Maths_4_macro.jl")
end
