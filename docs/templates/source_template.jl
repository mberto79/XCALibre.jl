# A new source: copy this file, rename Cooling, replace source, run it.
# The whole contract is in `?AbstractSource`; XCALibre's CI runs this file (test/gate/conventions.jl).
using XCALibre
using XCALibre.Testing
import XCALibre.ModelFramework: source

# volumetric cooling hv (T∞ - T) [W/m³] in a cell group: Su = hv T∞, Sp = -hv (Sp ≤ 0 keeps the matrix dominant)
struct Cooling{H,T} <: AbstractSource
    group::Symbol # a cell group: it acts there only
    hv::H
    T_inf::T
end
Cooling(group; hv, T_inf) = Cooling(group, hv, T_inf)

# (Su, Sp), or Su alone, formulas of what the signature names: the parameters, the fields of the region (`rho`) and their gradients (`grad(T)`)
@maths source((; hv, T_inf)::Cooling) = (hv*T_inf, -hv)

# binds on the T equation, inferred, allocation-free, Sp ≤ 0, assembles finite rows
mesh = add_cellgroup!(test_mesh_2d(8, 8), :fin, Rectangle([0.25, 0.25], [0.75, 0.75]))
test_source(Cooling(:fin; hv=1e3, T_inf=15.0); field=:T, case=() -> conduction_case(; mesh))

# in a case: Physics(...; sources=(T=(Cooling(:fin; hv=1e3, T_inf=15.0),),))
