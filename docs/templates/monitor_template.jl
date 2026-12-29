# A new monitor: copy this file, rename PeakTracker, replace update! and measure, run it.
# The whole contract is in `?AbstractMonitor`; XCALibre's CI runs this file (test/gate/conventions.jl).
using XCALibre
using XCALibre.Testing
import XCALibre.Driver: fields, update!, measure, measure_units
using XCALibre.ModelFramework: Bound, ScalarSpec

# the largest value of a cell field in the window: plain data. When it is taken (every, start, stop) and where its series goes
# are keywords every monitor has
struct PeakTracker <: AbstractMonitor
    field::Symbol
end

# what it keeps from step to step, allocated and checkpointed by the simulation
fields(::PeakTracker) = (peak=ScalarSpec(-Inf),)

# when the schedule fires; `maximum`, `volume_integral` and `surface_integral` are over the cells and faces of every rank
@maths update!((; peak, field)::PeakTracker) = peak .= max(peak, maximum(quantity(field)))

# one line of postProcessing/peaktracker_p.csv each time the schedule fires
@maths measure((; peak)::PeakTracker) = (; peak)
# the header's unit of `peak`, the dimension of the field (`peak [m^2/s^2]` for an incompressible `p`)
measure_units(m::Bound{PeakTracker}) = (peak=field_units(m.region, m.params.field),)

# binds, fires on its schedule, series and state round trip
test_monitor(PeakTracker(:p; every=Iterations(2)), () -> cavity_case(transient=true, iterations=6))

# in a case: Simulation(model, config; time, monitors=(PeakTracker(:p; every=Iterations(10)),))
