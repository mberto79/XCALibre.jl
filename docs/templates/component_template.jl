# A new component, a model without a mesh coupled to patches: copy this file, rename CellPack, replace ports, fields and
# update!, run it. The whole contract is in `?AbstractComponent`; XCALibre's CI runs this file (test/gate/conventions.jl).
using XCALibre
using XCALibre.Testing
import XCALibre.ModelFramework: ports, fields, units, start!, begin_step!, update!, residuals, set!

# a battery of one temperature T cooled through a cold plate: C dT/dt = P + Q, with Q the heat from the plate
@kwdef struct CellPack{F} <: AbstractComponent
    C::F = 2.0    # heat capacity
    P::F = 5.0    # heat released
    h::F = 50.0   # conductance per area of the contact with the plate
    T0::F = 300.0
end

# its ports, each joined to a patch by an interface of the case
ports(::CellPack) = (:plate,)
# its named values: kept by checkpoints, written to postProcessing/<name>/values.csv
fields(::CellPack) = (T=ScalarSpec(), T_old=ScalarSpec(), change=ScalarSpec())
# the dimensions of its parameters
units(::Type{<:CellPack}) = (C=SI.heat_capacity, P=SI.power, h=SI.heat_transfer_coefficient, T0=SI.temperature)

start!(m::Bound{<:CellPack}) = set!(m.T, m.params.T0)
begin_step!(m::Bound{<:CellPack}) = set!(m.T_old, m.T[])

# at the start of each coupling pass: the port reads what the plate has (`Q`, positive from the first side of the interface
# to the second) and takes what the law of the interface asks for (`T` and `h` of ConjugateHeat)
function update!(m::Bound{<:CellPack})
    (; C, P, h) = m.params
    T = m.T_old[] + m.region.clock.dt/C*(P + m.plate.Q)
    set!(m.change, abs(T - m.T[])/T)
    set!(m.T, T)
    set!(m.plate; T, h)
end
# tested by the coupling loop and `Converged()`, 1e-6 unless `convergence(m, name)` says otherwise
residuals(m::Bound{<:CellPack}) = (; T=m.change[])

# in a case: components=(pack=CellPack(),), an interface with map=Averaged(), and passes enough to meet its rtol
pack_case(pack; kw...) = Simulation(; regions=(; plate=slab_regions(time=Transient()).a), components=(; pack),
    interfaces=(contact=Interface(:plate => :right, :pack => :plate; law=ConjugateHeat(), map=Averaged()),),
    coupling=Partitioned(iterations=20), runtime=Runtime(iterations=4, dt=1e-2), kw...)

# runs it, and checks that it repeats after restore! and a restart
test_component(CellPack(), pack_case)
