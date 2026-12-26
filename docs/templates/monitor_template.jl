# A new monitor: copy this file, rename PeakTracker, replace update! and row, run it.
# The whole contract is in `?AbstractMonitor`; XCALibre's CI runs this file (test/gate/conventions.jl).
using XCALibre
using XCALibre.Testing
import XCALibre.Driver: fields, dependencies, setup, update!, row, row_units
using XCALibre.ModelFramework: Bound, ScalarSpec, set!

# the largest value of a cell field in the window: plain data. When it is taken (every, start, stop) and where its series goes
# are keywords every monitor has
struct PeakTracker <: AbstractMonitor
    field::Symbol
end

# what it keeps from step to step, allocated and checkpointed by the simulation, and what it reads, by name
fields(::PeakTracker) = (peak=ScalarSpec(),)
dependencies(m::PeakTracker) = (φ=m.field,)

# once, when the simulation is built: start afresh; it may return more, by name
setup(::PeakTracker, state) = (set!(state.peak, -Inf); (;))

# when the schedule fires; every rank calls it, so the reduction over ranks is here
function update!((; region, peak, φ)::Bound{PeakTracker})
    largest = maximum(Array(φ.values)[1:n_owned_cells(region.domain)])
    set!(peak, max(peak[], allreduce(region, max, largest)))
end

# one line of postProcessing/peaktracker_p.csv each time the schedule fires
row(m::Bound{PeakTracker}) = (peak=m.peak[],)
# the header's unit of `peak`, the dimension of the field (`peak [m^2/s^2]` for an incompressible `p`)
row_units(m::Bound{PeakTracker}) = (peak=field_units(m.region, m.params.field),)

# binds, fires on its schedule, row and state round trip
test_monitor(PeakTracker(:p; every=Iterations(2)), () -> cavity_case(transient=true, iterations=6))

# in a case: Simulation(model, config; runtime, monitors=(PeakTracker(:p; every=Iterations(10)),))
