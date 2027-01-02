export SurfaceRadiation, ExternalWall

# NEW SECTION: radiation between surfaces

const STEFAN_BOLTZMANN = 5.670374419e-8

"""
    SurfaceRadiation(; patches, emissivity, T_environment=nothing)

The radiation the grey, diffuse surfaces `patches`, `(:gas => :liner, :disc => :rim)`, exchange across a transparent gap,
a component of a simulation:

    components=(radiation=SurfaceRadiation(patches=(:gas => :liner, :disc => :rim), emissivity=(0.8, 0.6)),)

`emissivity` is a number, or one for each patch. A patch of a flow radiates into its region and that of a solid out of it. The patches
close the space between them, or `T_environment` (K) is the temperature of what they see through its openings. The heat each
face absorbs is `:q_rad`, which `ConjugateHeat(extra_flux=:q_rad)` and `ExternalWall(...; extra_flux=:q_rad)` add to the
balance of the surface; `Q` (W) in `postProcessing/<name>/values.csv` is that of each patch, negative where it loses heat.

The view factors are computed once, exact for flat faces that see all of each other; only the patches given hide one another.
Every rank holds those of all faces: their number is limited to about ten thousand.
"""
struct SurfaceRadiation{P<:Tuple,E,T} <: AbstractComponent
    patches::P
    emissivity::E
    T_environment::T
end
function SurfaceRadiation(; patches, emissivity, T_environment=nothing)
    patches = patches isa Pair ? (patches,) : Tuple(patches)
    all(e -> 0 < e <= 1, emissivity) || throw(ArgumentError("SurfaceRadiation: an emissivity is above 0 and at most 1, got $emissivity"))
    emissivity isa Number || length(emissivity) == length(patches) || throw(ArgumentError(
        "SurfaceRadiation: `emissivity` is a number or one for each of the $(length(patches)) patches, got $(length(emissivity))"))
    SurfaceRadiation(patches, emissivity isa Number ? map(_ -> emissivity, patches) : Tuple(emissivity), T_environment)
end
units(::Type{<:SurfaceRadiation}) = (T_environment=SI.temperature,)
const BoundRadiation = ModelFramework.Bound{<:SurfaceRadiation}

ports(c::SurfaceRadiation) = c.patches
# q_rad: the heat absorbed, linear about the surface temperature
fields(c::SurfaceRadiation) = (q_rad=PatchFieldSpec(c.patches, SVector{3}), Q=ScalarSpec(SVector{length(c.patches)}))

# J = εσT⁴ + (1 - ε)G and G = F J + F∞ σT∞⁴
function setup(c::SurfaceRadiation, state)
    sides = map(s -> surfaces(s), state.patches)
    polygons, normals = (reduce(vcat, map(x -> x[k], sides)) for k ∈ 1:2)
    length(polygons) <= 12_000 || throw(ArgumentError("SurfaceRadiation: $(length(polygons)) faces, of at most 12000: give fewer or coarser patches"))
    of_patch = reduce(vcat, map((s, k) -> fill(k, length(first(s))), sides, eachindex(sides)))
    open = !isnothing(c.T_environment)
    F, area = view_factors(polygons, normals; closed=!open)
    ε = Float64[c.emissivity[k] for k ∈ of_patch]
    outside = open ? 1 .- vec(sum(F; dims=2)) : zeros(length(area))
    G_outside = outside.*STEFAN_BOLTZMANN*Float64(something(c.T_environment, 0))^4
    (; F, area, ε, G_outside, of_patch, radiosity=lu!(I - (1 .- ε).*F), change=Ref(Inf))
end

# the corners and the normals into the gap of the faces of a patch, those of every rank
function surfaces(s)
    m = mesh(s.bound)
    flow = s.bound.models.flow
    σ = isnothing(flow) || prescribed(ModelFramework.params(flow)) ? 1 : -1 # a solid may move
    normals = SVector{3,Float64}[σ*n for n ∈ Array(PatchView(m, s.faces).normals)]
    first(allgather(s.bound, face_polygons(m, s.faces))), first(allgather(s.bound, normals))
end

function update!(m::BoundRadiation)
    (; F, area, ε, G_outside, of_patch, radiosity) = m
    gathered = map(s -> allgather(s.bound, Float64.(Array(values_on_patch(s, :T).values))), m.patches)
    T = reduce(vcat, map(first, gathered))
    emitted = STEFAN_BOLTZMANN.*T.^4
    G = F*(radiosity\(ε.*emitted .+ (1 .- ε).*G_outside)) .+ G_outside
    q = ε.*(G .- emitted)
    start = 0
    for (x, (all, mine)) ∈ zip(m.q_rad, gathered)
        own = start .+ mine
        copyto!(x, eltype(x)[SVector(q[i], -4ε[i]*STEFAN_BOLTZMANN*T[i]^3, T[i]) for i ∈ own])
        start += length(all)
    end
    Q = typeof(m.Q[])(ntuple(k -> sum(q[i]*area[i] for i ∈ eachindex(q) if of_patch[i] == k; init=0.0), length(m.patches)))
    m.change[] = norm(Q - m.Q[])/max(sum(abs(q)*a for (q, a) ∈ zip(q, area)), floatmin())
    set!(m.Q, Q)
end
residuals(m::BoundRadiation) = (; Q=m.change[])
checkpoint_state(m::BoundRadiation) = (; change=m.change[])
restore_state!(m::BoundRadiation, s::NamedTuple) = (m.change[] = s.change; nothing)

# NEW SECTION: the outer surface of a wall

"""
    ExternalWall(patch; h=0, T_inf=nothing, emissivity=0, T_rad=T_inf, extra_flux=nothing)

A wall that loses heat to surroundings the case does not solve, by convection to a fluid at `T_inf` with the coefficient `h`
(W/m²/K) and by radiation to surroundings at `T_rad`: `q = h (T_inf - T) + εσ(T_rad⁴ - T⁴)` into the domain, `T` that of the surface. A
condition of the temperature, or of the energy variable of a compressible flow. `extra_flux=:q_rad` adds the heat a
component gives on the patch (`SurfaceRadiation`).

# Example
    ExternalWall(:casing; h=25.0, T_inf=293.0, emissivity=0.8)
"""
struct ExternalWall{P,V,X,S} <: AbstractBoundary
    patch::P
    value::V # the Surroundings
    extra_flux::X # the name in a Val
    own::S # how the region conducts, set when the condition binds
end
function ExternalWall(patch::Symbol; h=0.0, T_inf=nothing, emissivity=0.0, T_rad=T_inf, extra_flux=nothing)
    h >= zero(h) && 0 <= emissivity <= 1 || throw(ArgumentError("ExternalWall(:$patch): `h` is not negative and `emissivity` between 0 and 1, got $h and $emissivity"))
    iszero(h) || !isnothing(T_inf) || throw(ArgumentError("ExternalWall(:$patch): `h` needs the temperature of the fluid, `T_inf`"))
    iszero(emissivity) || !isnothing(T_rad) || throw(ArgumentError("ExternalWall(:$patch): `emissivity` needs that of the surroundings, `T_rad`"))
    ExternalWall(patch, Surroundings(h, something(T_inf, InSI(0.0)), emissivity, something(T_rad, InSI(0.0))), _named(extra_flux), nothing)
end

struct Surroundings{H,T,E,R}
    h::H
    T_inf::T
    emissivity::E
    T_rad::R
end
units(::Type{<:Surroundings}) = (h=SI.heat_transfer_coefficient, T_inf=SI.temperature, T_rad=SI.temperature)
convert_value(::Type{E}, (; h, T_inf, emissivity, T_rad)::Surroundings) where E = Surroundings(map(eltype(E), (h, T_inf, emissivity, T_rad))...)
# (q, dq/dT) into a surface at the temperature T
@inline function heat_at((; h, T_inf, emissivity, T_rad)::Surroundings, T)
    εσ = emissivity*oftype(T, STEFAN_BOLTZMANN)
    h*(T_inf - T) + εσ*(T_rad - T)*(T_rad + T)*(T_rad^2 + T^2), -h - 4εσ*T^3
end

dependencies(bc::ExternalWall) = (; conducting_fields(bc.own)..., absorbed_fields(bc.extra_flux)...)
@inline function boundary_law(bc::ExternalWall, face, data, step)
    Tc = data.T[face.cell]
    # from the warmest of what it sees, where Newton falls to the root without overshoot
    k, T = cell_conductance(bc.own, face, data), max(Tc, bc.value.T_inf, bc.value.T_rad)
    heat(T) = map(+, heat_at(bc.value, T), absorbed(bc.extra_flux, face, data, T))
    # the surface temperature that balances the cell and the surroundings, by Newton
    for _ ∈ 1:30
        q, dq = heat(T)
        ΔT = (k*(Tc - T) + q)/(k - dq)
        T += ΔT
        abs(ΔT) <= sqrt(eps(T))*T && break
    end
    q, dq = heat(T)
    heat_exchange(bc.own, face, data, -dq, T, q)
end
