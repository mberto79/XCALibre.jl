# explicit part of ∇·τ, τ = μ_eff (∇U + (∇U)ᵀ - ⅔ (∇·U) I): ∇·(μ_eff dev2((∇U)ᵀ)), dev2(A) = A - ⅔ tr(A) I;
# the Laplacian ∇·(μ_eff ∇U) is implicit in the U equation, and this part vanishes for constant μ_eff
# in incompressible flow

"""
    transpose_stress!(source, mueff, gradU, U_BCs, time, config; cell_mueff=nothing)

Set `source` = ∇·(μ_eff dev2((∇U)ᵀ)) from the cell gradient `gradU` and the face viscosity
`mueff` (ν_eff for the incompressible solvers), using the current values of both. With the
cell viscosity `cell_mueff` (see `cell_nueff` and `cell_mueff`) internal and periodic faces
interpolate the product μ_eff dev2((∇U)ᵀ) of the two cells, and boundary faces use `mueff`
times the boundary-face gradient (see `_transpose_stress_boundary!`), whose fixed-value
conditions, including `DirichletFunction`, take their face value at `time`.
"""
function transpose_stress!(source, mueff, gradU, U_BCs, time, config; cell_mueff=nothing)
    mesh = source.mesh
    t = gradU.result # ghost values current: grad! exchanges its result
    _sync_cell_viscosity!(cell_mueff, mesh, config)
    tensor = Dev2(T(t))
    isnothing(cell_mueff) && return div!(source, mueff, tensor, U_BCs, config)
    div!(source, mueff, tensor, (), config; Γc=cell_mueff) # internal faces
    (; backend, workgroup) = config.hardware # div_tensor_periodic! still takes them
    for BC ∈ U_BCs
        _transpose_stress_boundary!(source, mueff, cell_mueff, tensor, t, gradU.field, BC, time, mesh, backend, workgroup)
    end
    nothing
end

# Boundary faces: owner-cell gradient with the condition's normal derivative (`_boundary_sngrad`,
# fixed values at `time`); periodic faces are internal faces of the pair (interpolated product, as
# `div!`); empty faces carry no flux.
_transpose_stress_boundary!(source, mueff, mueffc, tensor, gradU, U, ::Empty, time, mesh, backend, workgroup) =
    nothing

function _transpose_stress_boundary!(
    source, mueff, mueffc, tensor, gradU, U, BC::Union{Periodic,PeriodicParent}, time, mesh, backend, workgroup)
    div_tensor_periodic!(source, mueff, mueffc, tensor, BC, mesh, backend, workgroup)
end

function _transpose_stress_boundary!(source, mueff, mueffc, tensor, gradU, U, BC, time, mesh, backend, workgroup)
    (; IDs_range) = BC
    isempty(IDs_range) && return nothing
    (; cells, faces, boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = mesh
    launch!(_transpose_stress_boundary_kernel!, length(boundary_cells),
        source, mueff, gradU, U, BC, IDs_range, cells, faces, time,
        boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
    KernelAbstractions.synchronize(backend)
end

# _boundary_sngrad and _patch_gradient (boundary-face gradient) live in Calculate_0_divergence.jl

# one work item per boundary cell adds its faces of this patch in face order (deterministic)
@kernel inbounds=true function _transpose_stress_boundary_kernel!(
    source, mueff, gradU, U, BC, IDs_range, cells, faces, time,
    boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
    j = @index(Global)
    cID = boundary_cells[j]
    for k ∈ boundary_cell_faces_range[j]
        fID = boundary_cell_faces[k]
        fID ∈ IDs_range || continue
        normal, area, delta = faces.normal[fID], faces.area[fID], faces.delta[fID]
        TF = typeof(area)
        Mc = gradU[cID] # Mc[i,j] = ∂U_i/∂x_j
        Mb = _patch_gradient(Mc, _boundary_sngrad(BC, U[cID], delta, normal, faces, fID, time), normal)
        Tb = Mb' - TF(2)/3*tr(Mb)*I
        flux = mueff[fID]*(Tb*normal)*(area/cells.volume[cID])
        source.x[cID] += flux[1]
        source.y[cID] += flux[2]
        source.z[cID] += flux[3]
    end
end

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

_sync_cell!(field::ScalarField, mesh, config) = sync!(field, mesh, config)
_sync_cell!(field, mesh, config) = nothing
_sync_cell_viscosity!(c::CellViscosity, mesh, config) = begin
    _sync_cell!(c.rho, mesh, config); _sync_cell!(c.nu, mesh, config); _sync_cell!(c.nut, mesh, config)
end
_sync_cell_viscosity!(c, mesh, config) = nothing

"""
    cell_nueff(nu, turbulence)

Cell ν_eff = ν + ν_t for `transpose_stress!` in the incompressible solvers (ν alone for
laminar flow). `nu` must be a cell value (constant or cell field); `nothing` otherwise, and
the term then uses the face viscosity at every face.
"""
cell_nueff(nu::Union{ConstantScalar,ScalarField}, turbulence) =
    CellViscosity(nothing, nu, _cell_nut(turbulence))
cell_nueff(nu, turbulence) = nothing

"""
    cell_mueff(rho, nu, turbulence)

Cell μ_eff = ρ(ν + ν_t) for `transpose_stress!` in the compressible and multiphase solvers,
the cell counterpart of their face `mueff = rhof*(nuf + nutf)`. `rho` and `nu` must be cell
values (constant or cell fields); `nothing` otherwise.
"""
cell_mueff(rho::Union{ConstantScalar,ScalarField}, nu::Union{ConstantScalar,ScalarField}, turbulence) =
    CellViscosity(rho, nu, _cell_nut(turbulence))
cell_mueff(rho, nu, turbulence) = nothing
