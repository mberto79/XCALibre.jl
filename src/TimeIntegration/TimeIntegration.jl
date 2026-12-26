"""
    TimeIntegration

How a solution moves in time: the time schemes and their weights, the clock of a run, and the quantities a region carries
from one step to the next. It knows fields and numbers only: no mesh, equation or physical meaning.
"""
module TimeIntegration

using Adapt
using KernelAbstractions
using XCALibre.Multithread
using XCALibre.Multithread: plain
using XCALibre.Fields
using XCALibre.Fields: arrays
import XCALibre.ModelFramework: contract, begin_step!

include("TimeIntegration_0_schemes.jl")
include("TimeIntegration_1_stages.jl")
include("TimeIntegration_2_explicit.jl")
include("TimeIntegration_3_clock.jl")
include("TimeIntegration_4_history.jl")
include("TimeIntegration_5_quantities.jl")

end
