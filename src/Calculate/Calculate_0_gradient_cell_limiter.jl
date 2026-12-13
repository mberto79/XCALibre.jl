# Cell-based gradient limiters (Barth-Jespersen family, cf. OpenFOAM cellLimitedGrad): one factor in [0,1] per cell, the
# minimum over its faces of a ratio keeping the extrapolated face value within the min/max of the cell and its neighbours.

export limit!, limiter_ratio, limiter_work
export limit_gradient!
export CellBased

"""
    CellBased(level=1.0)

Barth-Jespersen cell limiter, selected with `Schemes(limiter=CellBased())`: the gradient is scaled so the values
extrapolated to the faces stay within the minimum and maximum of the cell and its face neighbours. `level` (0-1)
sets the strength: 1 limits fully, 0 not at all.
"""
struct CellBased{T<:Real} <: GradientLimiter
    level::T
end
Adapt.@adapt_structure CellBased
CellBased() = CellBased(1.0)
function CellBased(level)
    (0 ≤ level ≤ 1) || error("CellBased limiter: `level` must be between 0 and 1, got $level")
    return CellBased{typeof(float(level))}(float(level))
end

"""
    limit!(limiter::GradientLimiter, ∇φ::Grad, φ, work)

Limits the gradient `∇φ` of `φ` in place and exchanges it in parallel runs. `work` is what
`limiter_work(limiter, mesh)` returned. A limiter of the neighbour min/max kind implements `limiter_ratio`
only and inherits this pass; others (`FaceBased`, `MFaceBased`) implement `limit!` itself.
"""
limit!(::NoLimiter, ∇φ, φ, work) = nothing
limit!(lim::GradientLimiter, ∇φ, φ, work) = (_limit_cells!(lim, ∇φ, φ); exchange!(∇φ.result))

"""
    limiter_work(limiter::GradientLimiter, mesh)

Work arrays that `limit!(limiter, ...)` needs, made when the gradient is bound; `nothing` by default.
"""
limiter_work(::GradientLimiter, mesh) = nothing

"""
    limiter_ratio(limiter::GradientLimiter, Δmax, Δmin, Δface, cell)

The limiting factor one face asks of its cell, for limiters that inherit the neighbour min/max pass of
`limit!`. `Δmax` and `Δmin` are the largest and smallest neighbour value minus the cell value, `Δface` the
change extrapolated from the cell centre to the face centre with the unlimited gradient (non-zero), and `cell`
gives `cell.volume` and `cell.h`, the cell length scale (cube root of the volume, square root of the area on 2D
meshes). The cell keeps the smallest factor over its faces, and at most 1.
"""
@inline function limiter_ratio(l::CellBased, Δmax, Δmin, Δface, cell)
    r = (Δface > zero(Δface) ? Δmax : Δmin)/Δface
    one(r) - oftype(r, l.level)*(one(r) - r)
end

# length scale computed only by the limiters that read it
struct LimiterCell{V,P}
    volume::V
    power::P
end
@inline Base.getproperty(c::LimiterCell, s::Symbol) =
    s === :h ? getfield(c, :volume)^getfield(c, :power) : getfield(c, s)

# exponent turning the cell measure into a length (2D meshes store the cell area as volume)
_cell_length_power(::Mesh2) = 1//2
_cell_length_power(::Mesh3) = 1//3
_cell_length_power(mesh::AbstractMesh) = _cell_length_power(mesh.mesh) # wrapped meshes (DistributedMesh)

function _limit_cells!(lim, ∇φ, φ::ScalarField)
    mesh = ∇φ.mesh
    (; cells, cell_neighbours, cell_faces, faces) = mesh
    power = _get_float(mesh)(_cell_length_power(mesh))
    (; x, y, z) = ∇φ.result
    launch!(_limit_cells_kernel!, length(cells), lim, power, x, y, z, φ, cells, cell_neighbours, cell_faces, faces)
end

function _limit_cells!(lim, ∇φ, φ::VectorField)
    mesh = ∇φ.mesh
    (; cells, cell_neighbours, cell_faces, faces) = mesh
    power = _get_float(mesh)(_cell_length_power(mesh))
    (; xx, xy, xz, yx, yy, yz, zx, zy, zz) = ∇φ.result
    n = length(cells)
    launch!(_limit_cells_kernel!, n, lim, power, xx, xy, xz, φ.x, cells, cell_neighbours, cell_faces, faces)
    launch!(_limit_cells_kernel!, n, lim, power, yx, yy, yz, φ.y, cells, cell_neighbours, cell_faces, faces)
    launch!(_limit_cells_kernel!, n, lim, power, zx, zy, zz, φ.z, cells, cell_neighbours, cell_faces, faces)
end

@kernel function _limit_cells_kernel!(lim, power, x, y, z, F, cells, cell_neighbours, cell_faces, faces)
    cID = @index(Global)

    @inbounds begin
        faces_range = cells.faces_range[cID]
        phiP = F[cID]
        phiMax = phiP
        phiMin = phiP

        for fi ∈ faces_range
            phiN = F[cell_neighbours[fi]]
            phiMax = max(phiN, phiMax)
            phiMin = min(phiN, phiMin)
        end

        grad0 = SVector{3}(x[cID], y[cID], z[cID])
        cc = cells.centre[cID]
        cell = LimiterCell(cells.volume[cID], power)
        limiter = one(phiP)
        ϵ = 10 * eps(phiP)

        for fi ∈ faces_range
            δϕ = (faces.centre[cell_faces[fi]] - cc)⋅grad0
            if abs(δϕ) > ϵ
                limiter = min(limiter, limiter_ratio(lim, phiMax - phiP, phiMin - phiP, δϕ, cell))
            end
        end
        grad0 *= limiter
        x.values[cID] = grad0[1]
        y.values[cID] = grad0[2]
        z.values[cID] = grad0[3]
    end
end

limit_gradient!(lim::GradientLimiter, ∇F, F, config) = limit!(lim, ∇F, F, limiter_work(lim, ∇F.mesh))
limit_gradient!(::Nothing, ∇F, F, config) = nothing
