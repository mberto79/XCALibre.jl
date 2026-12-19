module Preprocess

using StaticArrays

using LinearAlgebra
using SparseMatricesCSR
# using ThreadedSparseCSR

using Adapt
using KernelAbstractions
import KernelAbstractions as KA
using XCALibre.Multithread
using XCALibre.Mesh
using XCALibre.Fields
using XCALibre.Calculate
using XCALibre.Discretise
using XCALibre.ModelPhysics
import XCALibre.ModelFramework: units
using XCALibre.ModelFramework: SI
# using XCALibre.Turbulence

include("setFields.jl")
include("initial.jl")

end
