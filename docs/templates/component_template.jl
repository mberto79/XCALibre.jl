# A new component, a model without a mesh coupled to patches: copy this file, rename CellPack, replace ports, fields and
# update!, run it. The whole contract is in `?AbstractComponent`; XCALibre's CI runs this file (test/gate/conventions.jl).
using XCALibre
using XCALibre.Testing
import XCALibre.ModelFramework: ports, fields, units, update!, set!

# a battery of one temperature T cooled through a cold plate: C dT/dt = P + Q, with Q the heat from the plate
@kwdef struct CellPack{F} <: AbstractComponent
    C::F = 2.0    # heat capacity
    P::F = 5.0    # heat released
    h::F = 50.0   # conductance per area of the contact with the plate
    T0::F = 300.0
end

# its ports, each joined to a patch by an interface of the case
ports(::CellPack) = (:plate,)
# its named values: kept by checkpoints, written to postProcessing/<name>/values.csv. The change of each in a pass is its residual,
# tested by the coupling loop and `Converged()`, 1e-6 unless `tolerance(m, name)` says otherwise
fields(c::CellPack) = (T=ScalarSpec(c.T0),)
# the dimensions of its parameters
units(::Type{<:CellPack}) = (C=SI.heat_capacity, P=SI.power, h=SI.heat_transfer_coefficient, T0=SI.temperature)

# at the start of each coupling pass: the port has what the plate gives (`Q`, positive from the first side of the interface
# to the second) and takes what the law of the interface asks for (`T` and `h` of ConjugateHeat)
@maths function update!((; T, C, P, h, plate, Δt)::CellPack)
    T .= old(T) + Δt/C*(P + plate.Q)
    set!(plate; T, h)
end

# in a case: components=(pack=CellPack(),), an interface with map=Averaged(), and passes enough to meet its rtol
pack_case(pack; kw...) = Simulation(; regions=(; plate=slab_regions().a), components=(; pack),
    interfaces=(contact=Interface(:plate => :right, :pack => :plate; law=ConjugateHeat(), map=Averaged()),),
    coupling=Partitioned(passes=20), time=Transient(dt=1e-2, iterations=4), kw...)

# runs it, and checks that it repeats after restore! and a restart
test_component(CellPack(), pack_case)
