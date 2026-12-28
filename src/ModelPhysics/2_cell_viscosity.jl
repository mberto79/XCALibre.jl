_cell_nut(turbulence) = hasproperty(turbulence, :nut) ? turbulence.nut : 0

"""
    cell_nueff(nu, turbulence)

Cell ν_eff = ν + ν_t, the cell values of the stress viscosity in the incompressible solvers (ν alone for
laminar flow). `nu` must be a cell value (constant or cell field); `nothing` otherwise, and
the term then uses the face viscosity at every face.
"""
cell_nueff(nu::Union{ConstantScalar,ScalarField}, turbulence) = @field nu + $(_cell_nut(turbulence))
cell_nueff(nu, turbulence) = nothing

"""
    cell_mueff(rho, nu, turbulence)

Cell μ_eff = ρ(ν + ν_t), the cell values of the stress viscosity in the compressible and multiphase solvers,
the cell counterpart of their face `mueff = rhof*(nuf + nutf)`. `rho` and `nu` must be cell
values (constant or cell fields); `nothing` otherwise.
"""
cell_mueff(rho::Union{ConstantScalar,ScalarField}, nu::Union{ConstantScalar,ScalarField}, turbulence) =
    @field rho*(nu + $(_cell_nut(turbulence)))
cell_mueff(rho, nu, turbulence) = nothing
