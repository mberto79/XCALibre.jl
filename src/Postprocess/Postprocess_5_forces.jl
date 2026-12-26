export Forces, forces, SurfaceAverage, surface_average, PatchField

# NEW SECTION. Forces on patches

const PatchNames = Union{Symbol,Tuple,AbstractVector} # one patch or several

"""
    Forces(patch; rho=nothing, p_ref=0, point=[0, 0, 0], every=Iterations(1), start=nothing, stop=nothing,
        name=nothing, format=CSV())

Monitor of the force on `patch`, or on the sum of a tuple of patches: pressure force `Fp`, viscous force `Fv`
and the moment `M` of their sum about `point`, columns `Fpx … Mz`. The pressure force integrates
`ρ (p - p_ref)` with the owner-cell pressure; `rho` scales a kinematic pressure (incompressible runs,
default the fluid's density) and is not applied where `p` is absolute. The viscous force integrates `ρ` times the
traction of [`wall_shear_stress`](@ref): the stress the momentum equation applies at the face, the owner-cell
gradient of `U` with the normal gradient of its condition. Series `postProcessing/forces_<patch>.csv`; [`forces`](@ref) gives the same
numbers after the run.
"""
struct Forces{P,R,T,X,E,S,B,N,O,W} <: AbstractMonitor
    patch::P
    rho::R
    p_ref::T
    point::X
    every::E
    start::S
    stop::B
    name::N
    format::O
    state::W # the bound inputs (gradient, densities, conditions), set by setup
end
function Forces(patch::PatchNames; rho=nothing, p_ref=0.0, point=SVector(0.0, 0.0, 0.0), every=Iterations(1), start=nothing,
        stop=nothing, name=nothing, format=CSV())
    Forces(_patches(patch), rho, p_ref, Tuple(point), every, start, stop, name, format, nothing)
end
units(::Type{<:Forces}) = (rho=SI.density, p_ref=SI.of(:p), point=SI.distance)
_patches(p::Symbol) = p
_patches(p) = Tuple(Symbol.(p))

setup(m::Forces, region) = Forces(m.patch, m.rho, m.p_ref, m.point, m.every, m.start, m.stop, m.name, m.format,
    _force_inputs(region, m.rho; bound=true))
update!(::Forces, region) = nothing
function row(m::Forces, region)
    (; pressure, viscous, moment) = _forces(m.state, region, m.patch, m.p_ref, m.point)
    (Fpx=pressure[1], Fpy=pressure[2], Fpz=pressure[3], Fvx=viscous[1], Fvy=viscous[2], Fvz=viscous[3],
        Mx=moment[1], My=moment[2], Mz=moment[3])
end
row_units(::Forces, region) = (Fpx=SI.force, Fpy=SI.force, Fpz=SI.force, Fvx=SI.force, Fvy=SI.force, Fvz=SI.force,
    Mx=SI.force*SI.distance, My=SI.force*SI.distance, Mz=SI.force*SI.distance)

"""
    forces(sim, patch; rho=nothing, p_ref=0, point=[0, 0, 0], units=false)

The force on `patch` (or a tuple of patches; `:fluid => :wall` with several regions) now, as [`Forces`](@ref) computes it: a `NamedTuple` with
`pressure`, `viscous`, `moment` (about `point`), `patch` and `time`, in SI; the forces and moment as quantities
with `units=true` (`using Unitful`). Collective on a distributed mesh.
"""
function forces(sim, patch; rho=nothing, p_ref=0.0, point=SVector(0.0, 0.0, 0.0), units::Bool=false)
    region, p = of_region(has_patch, sim, patch)
    p = _patches(p)
    rho, p_ref, point = to_si(rho, SI.density, "`rho`"), to_si(p_ref, field_units(region, :p), "`p_ref`"),
        to_si(point, SI.distance, "`point`")
    F = _forces(_force_inputs(region, rho), region, p, p_ref, point)
    q(x, d) = units ? with_units(x, d) : x
    (; patch=p, time=region.clock.time, pressure=q(F.pressure, SI.force), viscous=q(F.viscous, SI.force),
        moment=q(F.moment, SI.force*SI.distance))
end

# today's Physics carries the fluid and turbulence models until models are bound parts
function _force_inputs(region, rho; bound=false)
    model, config = region.models, region.numerics
    TF = value_type(mesh(region))
    (; U, p) = model.flow
    kinematic = isnothing(momentum_density(params(model.flow)))
    rhov = kinematic && rho !== nothing ? ConstantScalar(TF(rho)) : model.material.rho
    rhop = kinematic ? rhov : ConstantScalar(one(TF)) # absolute pressure is not scaled
    nut = hasproperty(model.turbulence, :nutf) ? model.turbulence.nutf : ConstantScalar(zero(TF)) # wall-face νt
    # a monitor's gradient follows the region (clock, mesh changes); a query's is made for the time now
    at = bound ? (; region) : (; mesh=mesh(region), clock=Clock(TF; time=region.clock.time))
    schemes = config.schemes
    bcs = specialise(config.boundaries.U, U, mesh(region), :U)
    gradU = schemes isa NamedTuple && haskey(schemes, :U) ? Grad(U, schemes.U; bcs, at...) : Grad(U; bcs, at...)
    (; U, p, gradU, rhop, rhov, nu=model.material.nu, nut, bcs, boundary_info=boundary_map(model.domain))
end

# pressure and viscous force and moment, summed over the patches
function _forces(s, region, patches, p_ref, point)
    grad!(s.gradU)
    TF = value_type(mesh(region))
    t = TF(region.clock.time)
    F = sum(_patches_of(patches)) do patch
        bc = _patch_bc(s.bcs, boundary_index(s.boundary_info, patch))
        _patch_force(region, patch, s, bc, TF(p_ref), SVector{3,TF}(point...), t)
    end
    (pressure=F[SVector(1, 2, 3)], viscous=F[SVector(4, 5, 6)], moment=F[SVector(7, 8, 9)])
end
_patches_of(p::Symbol) = (p,)
_patches_of(p::Tuple) = p

# products in the order of today's force functions, so their results are unchanged
function _patch_force(region, patch, s, bc, p_ref, x0, t)
    (; U, p, rhop, rhov, nu, nut) = s
    gradU = s.gradU.result
    m = mesh(region)
    (; faces, boundary_cellsID) = m
    F = patch_sum(patch_faces(region, patch), faces.area) do fID
        cID = boundary_cellsID[fID]
        A = faces.area[fID]
        Fp = rhop[cID]*(p[cID] - p_ref)*(A*faces.normal[fID])
        Fv = rhov[cID]*A*_viscous_traction(bc, U[cID], gradU[cID], nu[cID] + nut[fID], faces, fID, t)
        vcat(Fp, Fv, (faces.centre[fID] - x0) × (Fp + Fv))
    end
    allreduce_sum(region, F)
end

# kinematic force per area on face fID, -ν_eff τ_b·n/μ: the momentum boundary stress
_viscous_traction(BC, Uc, Mc, nueff, faces, fID, time) =
    carries_shear(BC) ? -nueff*boundary_stress(BC, Uc, Mc, faces, fID, time) : zero(Uc)

# NEW SECTION. Averages on patches and volumes

"""
    SurfaceAverage(field, patch; weight=Area(), every=Iterations(1), start=nothing, stop=nothing, name=nothing,
        format=CSV())

Monitor of the mean of `field` (a name) on `patch`, weighted by the face area or, with `weight=MassFlux()`, by
the face flux; the boundary values its conditions give. Columns `mean` (scalar) or `x`, `y`, `z`. Series
`postProcessing/surfaceaverage_<field>_<patch>.csv`; [`surface_average`](@ref) gives the same value.
"""
struct SurfaceAverage{W,E,S,B,N,O,F} <: AbstractMonitor
    field::Symbol
    patch::Symbol
    weight::W
    every::E
    start::S
    stop::B
    name::N
    format::O
    state::F # the boundary values, set by setup
end
SurfaceAverage(field::Symbol, patch::Symbol; weight=Area(), every=Iterations(1), start=nothing, stop=nothing,
    name=nothing, format=CSV()) = SurfaceAverage(field, patch, weight, every, start, stop, name, format, nothing)

setup(m::SurfaceAverage, region) = SurfaceAverage(m.field, m.patch, m.weight, m.every, m.start, m.stop, m.name,
    m.format, _boundary_values(region, m.field))
update!(::SurfaceAverage, region) = nothing
row(m::SurfaceAverage, region) = _named(_surface_average(m.state, region, m.patch, m.weight))
row_units(m::SurfaceAverage, region) = _units_of(region, m.field, _named)
# `name(x)` of a sample value of field `n`, each entry the field's dimension
_units_of(region, n, name) = (d = field_units(region, n); map(_ -> d, name(_region_field(region, n) isa VectorField ? zero(SVector{3,Float64}) : 0.0)))

_named(x::Number) = (mean=x,)
_named(x::SVector{3}) = (x=x[1], y=x[2], z=x[3])

"""
    surface_average(sim, field, patch; weight=Area())

The mean of `field` (a name) on `patch` now, as [`SurfaceAverage`](@ref) computes it: a number, or an
`SVector` for a vector field. Collective on a distributed mesh.
"""
function surface_average(sim, field::Symbol, patch; weight=Area())
    region, p = of_region((r, x) -> has_patch(r, x) && has_field(r, field), sim, patch)
    _surface_average(_boundary_values(region, field), region, p, weight)
end

# the cell field, its face field and conditions: the boundary values are set at each evaluation
function _boundary_values(region, name::Symbol)
    φ = _region_field(region, name)
    (; φ, φf=φ isa VectorField ? FaceVectorField(mesh(region)) : FaceScalarField(mesh(region)),
        bcs=getproperty(region.numerics.boundaries, name))
end

function _set_boundary_values!((; φ, φf, bcs), region)
    interpolate!(mesh(region), φf, φ)
    correct_boundaries!(mesh(region), φf, φ, bcs, region.clock.time)
end

function _surface_average(s, region, patch, weight)
    _set_boundary_values!(s, region)
    φf = s.φf
    w = surface_integral(region, patch, (fID, d) -> one(eltype(d.faces.area)); weight)
    surface_integral(region, patch, (fID, d) -> φf[fID]; weight)/w
end

"""
    volume_average(sim, field)

The volume-weighted mean of the cell field `field` (a name) over the mesh, as `volume_average(region, φ)`.
"""
Calculate.volume_average(sim, field::Union{Symbol,Pair{Symbol,Symbol}}) =
    ((r, n) = of_region(has_field, sim, field); Calculate.volume_average(r, _region_field(r, n)))

function _region_field(region, name)
    haskey(region.fields, name) || throw(ArgumentError(
        "the region has no field $name; it has $(join(keys(region.fields), ", "))"))
    region.fields[name]
end

# NEW SECTION. Values on one patch

"""
    PatchField(region, patch, f)

The values `f(face, data)` on the faces of `patch` (see [`surface_integral`](@ref)), with the patch name,
its face range in the mesh of this rank and the time: `values` is an array on the device of the region.
On a distributed mesh each rank holds its own faces; `sum(pf)`, `surface_integral(pf)` (area-weighted
sum) and `surface_average(pf)` combine the ranks.
"""
struct PatchField{V,R,T,G}
    patch::Symbol
    faces::R
    time::T
    values::V
    region::G
end
function PatchField(region::Region, patch::Symbol, f::F) where F
    m = mesh(region)
    faces = patch_faces(region, patch)
    data = (; faces=m.faces, owner=m.boundary_cellsID)
    PatchField(patch, faces, region.clock.time, patch_values(fID -> f(fID, data), faces, m.faces.area), region)
end
Fields.location(pf::PatchField) = AtPatch(pf.patch)
Base.show(io::IO, pf::PatchField) = print(io, "PatchField(:", pf.patch, ", ", length(pf.faces), " faces, time=", pf.time, ")")

Base.sum(pf::PatchField) = allreduce_sum(pf.region, isempty(pf.values) ? zero(eltype(pf.values)) : sum(pf.values))
function surface_integral(pf::PatchField)
    v, A, i0 = pf.values, mesh(pf.region).faces.area, first(pf.faces) - 1
    allreduce_sum(pf.region, patch_sum(k -> v[k]*A[k + i0], 1:length(v), v))
end
surface_average(pf::PatchField) = surface_integral(pf)/
    surface_integral(pf.region, pf.patch, (fID, d) -> one(eltype(d.faces.area)))
