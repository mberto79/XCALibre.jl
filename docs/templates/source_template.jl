# A new source: copy this file, rename Cooling, replace source, run it.
# The whole contract is in `?AbstractSource`; XCALibre's CI runs this file (test/gate/conventions.jl).
using XCALibre
using XCALibre.Testing
import XCALibre.ModelFramework: source, dependencies

# volumetric cooling hv (T∞ - T) [W/m³] in a cell group: Su = hv T∞, Sp = -hv (Sp ≤ 0 keeps the matrix dominant)
struct Cooling{G,H,T} <: AbstractSource
    group::G # a cell group's name, its index after bind; a type parameter so bind can replace it
    hv::H
    T_inf::T
end
Cooling(group; hv, T_inf) = Cooling(group, hv, T_inf)

# per cell, inside the assembly kernel: no allocation, no host work
@inline source(c::Cooling, cell, data, step) = (c.hv*c.T_inf, -c.hv)

# a source reading fields names them, read in `source` as data.rho[cell], data.gT[cell]:
# dependencies(::Type{<:Cooling}) = (rho=:rho, gT=grad(:T))

# binds on the T equation, inferred, allocation-free, Sp ≤ 0, assembles finite rows
mesh = add_cellgroup!(test_mesh_2d(8, 8), :fin, Rectangle([0.25, 0.25], [0.75, 0.75]))
test_source(Cooling(:fin; hv=1e3, T_inf=15.0); field=:T, case=() -> conduction_case(; mesh))

# in a case: Physics(...; sources=(T=(Cooling(:fin; hv=1e3, T_inf=15.0),),))
