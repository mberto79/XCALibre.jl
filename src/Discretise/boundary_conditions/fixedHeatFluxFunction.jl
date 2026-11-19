export FixedHeatFluxFunction


"""
    FixedHeatFluxFunction <: AbstractNeumann

Wall heat flux boundary condition for a temperature field, with the flux supplied
by a user function of position and time.

This is [`FixedHeatFlux`](@ref) with a time- and space-varying value. Everything
about the discretisation is identical; only the evaluation of `q` differs.

# Inputs
- `ID` Name of the boundary given as a symbol (e.g. `:tankWallUllage`).
- `value` Function `f(coords, time, index) -> q`, heat flux in W/m^2,
  **positive into the domain**.
- `IDs_range` Range of indices to access boundary patch faces.

# Function requirements

    f(coords, time, index) = q::Number

`coords` is the face-centre coordinate vector, `time` is the current simulation
time in seconds, and `index` is the local face index from `1` to `N` on the
patch. Anything captured by the closure must be `isbits` for the GPU path.

# Example

A vapour-side wall load that decays from 18 W to 5 W with a 2 h time constant,
converted to a flux over a patch of area `A`:

    qv(t) = (5.0 + 13.0*exp(-t/7200.0))/A
    FixedHeatFluxFunction(:tankWallUllage, (xyz, t, i) -> qv(t))

# Why this exists

A *constant* flux equal to the time-average of a decaying load is exact only at
the averaging horizon and too low at every earlier time. When the comparison is
against a measured trajectory rather than an endpoint, that bias is systematic -
see the K-Site case, where it under-delivered 30% of the ullage energy over the
window being compared.

# Implementation

Identical to [`FixedHeatFlux`](@ref): a prescribed inward flux `q` fixes
`keff*(dT/dn)_out = q`, contributing the known value `+q*area` to the right-hand
side and nothing to the diagonal. `q = 0` reduces exactly to `Zerogradient`.

`time` is threaded from `apply_boundary_conditions!`, which the two-phase energy
solve already calls with the current simulation time.
"""
struct FixedHeatFluxFunction{I,V,R<:UnitRange} <: AbstractNeumann
    ID::I
    value::V
    IDs_range::R
end
Adapt.@adapt_structure FixedHeatFluxFunction


@define_boundary FixedHeatFluxFunction Laplacian{Linear} begin
    area = faces.area[fID]
    q = bc.value(faces.centre[fID], time, i)
    0.0, -term.sign*q*area
end

@define_boundary FixedHeatFluxFunction Divergence{Linear} begin
    ap = term.sign*(term.flux[fID])
    ap, 0.0
end

@define_boundary FixedHeatFluxFunction Divergence{Upwind} begin
    ap = term.sign*(term.flux[fID])
    ap, 0.0
end

@define_boundary FixedHeatFluxFunction Divergence{LUST} begin
    ap = term.sign*(term.flux[fID])
    ap, 0.0
end

# Bounded: upwind (ap, 0) minus ap on the diagonal -> (0, 0)
@define_boundary FixedHeatFluxFunction Divergence{BoundedUpwind} begin
    0.0, 0.0
end

@define_boundary FixedHeatFluxFunction Si begin
    0.0, 0.0
end
