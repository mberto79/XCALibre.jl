# A new monitor: copy this file, rename PeakTracker, replace update! and row, run it.
# The whole contract is in `?AbstractMonitor`; XCALibre's CI runs this file (test/gate/conventions.jl).
using XCALibre
using XCALibre.Testing
import XCALibre.Driver: setup, update!, row, row_units, checkpoint_state, restore_state!

# the largest value of a cell field in the window; the schedule (every, start, stop) is kept by the driver
struct PeakTracker{E,S1,S2} <: AbstractMonitor
    field::Symbol
    every::E
    start::S1
    stop::S2
    peak::Base.RefValue{Float64}
end
PeakTracker(field::Symbol; every=Iterations(1), start=nothing, stop=nothing) = PeakTracker(field, every, start, stop, Ref(-Inf))

# once, when the simulation is built: resolve the field by name, start afresh
function setup(m::PeakTracker, region)
    haskey(region.fields, m.field) || throw(ArgumentError("PeakTracker: the region has no field $(m.field)"))
    m.peak[] = -Inf
    m
end

# when the schedule fires; every rank calls it, so the reduction over ranks is here
function update!(m::PeakTracker, region)
    values = Array(region.fields[m.field].values)[1:n_owned_cells(region.domain)]
    m.peak[] = max(m.peak[], allreduce(region, max, maximum(values)))
    nothing
end

# one line of postProcessing/peaktracker_p.csv each time the schedule fires
row(m::PeakTracker, region) = (peak=m.peak[],)
# the header's unit of `peak`, the dimension of the field (`peak [m^2/s^2]` for an incompressible `p`)
row_units(m::PeakTracker, region) = (peak=field_units(region, m.field),)

# state a restart puts back
checkpoint_state(m::PeakTracker) = (peak=m.peak[],)
restore_state!(m::PeakTracker, data) = (m.peak[] = data.peak; nothing)

# binds, fires on its schedule, row and state round trip
test_monitor(PeakTracker(:p; every=Iterations(2)), () -> cavity_case(transient=true, iterations=6))

# in a case: Simulation(model, config; runtime, monitors=(PeakTracker(:p; every=Iterations(10)),))
