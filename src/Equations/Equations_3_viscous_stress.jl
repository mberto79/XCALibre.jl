# Cell μ_eff = ρ(ν + ν_t), evaluated on access. `rho === nothing` gives the kinematic ν_eff of
# the incompressible solvers and `nut === nothing` laminar flow; `nu` and `rho` may be constant
# (ConstantScalar) or cell fields.
struct CellViscosity{R,N,F}
    rho::R
    nu::N
    nut::F
end
Adapt.@adapt_structure CellViscosity

@inline _add_nut(::Nothing, i, nu) = nu
@inline _add_nut(nut, i, nu) = nu + nut[i]
@inline _times_rho(::Nothing, i, nueff) = nueff
@inline _times_rho(rho, i, nueff) = rho[i]*nueff
@inline Base.getindex(c::CellViscosity, i::Integer) = _times_rho(c.rho, i, _add_nut(c.nut, i, c.nu[i]))

_cell_nut(turbulence) = hasproperty(turbulence, :nut) ? turbulence.nut : nothing

"""
    cell_nueff(nu, turbulence)

Cell ν_eff = ν + ν_t, the cell view of the stress viscosity in the incompressible solvers (ν alone for
laminar flow). `nu` must be a cell value (constant or cell field); `nothing` otherwise, and
the term then uses the face viscosity at every face.
"""
cell_nueff(nu::Union{ConstantScalar,ScalarField}, turbulence) =
    CellViscosity(nothing, nu, _cell_nut(turbulence))
cell_nueff(nu, turbulence) = nothing

"""
    cell_mueff(rho, nu, turbulence)

Cell μ_eff = ρ(ν + ν_t), the cell view of the stress viscosity in the compressible and multiphase solvers,
the cell counterpart of their face `mueff = rhof*(nuf + nutf)`. `rho` and `nu` must be cell
values (constant or cell fields); `nothing` otherwise.
"""
cell_mueff(rho::Union{ConstantScalar,ScalarField}, nu::Union{ConstantScalar,ScalarField}, turbulence) =
    CellViscosity(rho, nu, _cell_nut(turbulence))
cell_mueff(rho, nu, turbulence) = nothing
